"""
v4_common.py — shared core of the model code (paths, data, batching, metrics, artifacts).

Everything comparison-critical lives in three modules:
    v4_common.py   data layer, metrics, artifact writer, statistics helpers
    v4_degrade.py  every degradation, its severity and its integrity target
    v4_models.py   every model (proposed, ablations, baselines, TMC)

The folders come from config.py (see the README); each one can be overridden with the
environment variable named there.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    _HAS_TORCH = True
except Exception:  # analysis can run without torch
    torch = None  # type: ignore
    _HAS_TORCH = False

for _s in (sys.stdout, sys.stderr):
    try:
        if getattr(_s, "encoding", "") and _s.encoding.lower() not in ("utf-8", "utf8"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent

# ============================================================================
# 1. PATHS (config.py; each folder can be overridden with the environment variable named there)
# ============================================================================
def _load_config():
    import importlib.util
    spec = importlib.util.spec_from_file_location("bgf_model_config", HERE / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CONFIG = _load_config()
PHASE5_ROOT = Path(CONFIG.PHASE5_ROOT)        # Phase-5 windows of the 22 participants (preprocessing output)
CALIB_SPLITS = Path(CONFIG.CALIB_SPLITS)      # Phase-3 calibration splits (transfer learning)
EXTERNAL_ROOT = Path(CONFIG.EXTERNAL_ROOT)    # windows of the 8 unseen participants (preprocessing output)
EXTRA_ROOT = Path(CONFIG.EXTRA_ROOT)          # extra windows written by v4_extra_windows.py
OUT_ROOT = Path(CONFIG.FITS_ROOT)             # one folder per fit: predictions, metrics, weights
RESULTS_ROOT = Path(CONFIG.RESULTS_ROOT)      # tables and figures

SPLIT_MAP = PHASE5_ROOT / "phase5_window_split_map.csv"
WINDOW_MANIFEST = PHASE5_ROOT / "phase5_window_manifest.csv"
SKIPPED_WINDOWS = PHASE5_ROOT / "phase5_skipped_windows.csv"
FOLD_STATS_DIR = PHASE5_ROOT / "fold_stats"
FEATURE_SCHEMA = PHASE5_ROOT / "phase5_feature_schema.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import v4_metrics as PL  # noqa: E402  (metric functions copied unchanged from the earlier pipeline)

# ============================================================================
# 2. CONSTANTS
# ============================================================================
MODALITIES: Tuple[str, ...] = ("EEG", "EMG", "ET")
TASK_NAMES = PL.TASK_NAMES
T_WIN = 500
FS = 250.0
STRIDE = 62
CORRUPTION_SEED = 12345           # same constant as the earlier pipeline
V4_CONTRACT_VERSION = "v4.1"      # v4.1: + single-sensor / no-transition models (2026-10-06)

# ET channel groups (canonical Phase-5 order). 27 real channels + 6 placeholders
# (Distance/Camera) that never contained data (mean 0, std 1 in every fold).
ET_GROUPS: Dict[str, List[int]] = {
    "PUPIL": [0, 1],
    "GAZE2D": [2, 3, 4, 5],
    "HEADIMU": list(range(6, 15)),
    "EYE3D": list(range(15, 27)),
}
ET_REAL = list(range(27))
ET_GAZE_X = [2, 4]
ET_GAZE_Y = [3, 5]


def load_feature_schema() -> Dict[str, List[str]]:
    raw = json.load(open(FEATURE_SCHEMA))
    sch = raw["feature_arrays"]
    return {"EEG": list(sch["X_EEG"]), "EMG": list(sch["X_EMG"]), "ET": list(sch["X_ET"])}


def get_dims() -> Dict[str, int]:
    s = load_feature_schema()
    return {m: len(s[m]) for m in MODALITIES}


def check_et_schema() -> None:
    """Fail loudly if the ET channel order differs from the groups above."""
    et = load_feature_schema()["ET"]
    expect = {0: "ET_PupilLeft", 2: "ET_GazeLeftx", 3: "ET_GazeLefty", 6: "ET_GyroX",
              12: "ET_HeadRotationPitch", 15: "ET_Gaze3dEyeballXLeft", 26: "ET_Gaze3dOpticalAxisZRight"}
    bad = {i: (et[i] if i < len(et) else None, n) for i, n in expect.items() if i >= len(et) or et[i] != n}
    if bad:
        raise ValueError(f"ET channel order changed; update ET_GROUPS. mismatches={bad}")


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def device_auto() -> "torch.device":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# 3. SPLIT MAP / FOLD STATS
# ============================================================================
def load_split_map() -> pd.DataFrame:
    sm = pd.read_csv(SPLIT_MAP)
    need = {"fold_id", "split", "window_id", "subject_id", "shard_path", "shard_row", "y_task", "y_action"}
    miss = need - set(sm.columns)
    if miss:
        raise ValueError(f"split map missing columns {sorted(miss)}")
    sm["split"] = sm["split"].astype(str).str.lower().str.strip()
    return sm


def all_folds(sm: pd.DataFrame) -> List[int]:
    return sorted(int(f) for f in sm.fold_id.unique())


def audit_folds(sm: pd.DataFrame) -> None:
    for f, g in sm.groupby("fold_id"):
        subs = {s: set(g[g.split == s].subject_id) for s in ("train", "val", "test")}
        assert not (subs["train"] & subs["test"]), f"fold {f}: train/test subject overlap"
        assert not (subs["val"] & subs["test"]), f"fold {f}: val/test subject overlap"
        assert not (subs["train"] & subs["val"]), f"fold {f}: train/val subject overlap"
        assert len(subs["test"]) == 1, f"fold {f}: expected one test subject"
        assert (g.groupby("window_id").split.nunique() <= 1).all(), f"fold {f}: window crosses splits"


def fold_subjects(sm: pd.DataFrame, fold_id: int) -> Dict[str, List[int]]:
    g = sm[sm.fold_id == fold_id]
    return {s: sorted(int(x) for x in g[g.split == s].subject_id.unique()) for s in ("train", "val", "test")}


def load_fold_stats(fold_id: int, dims: Dict[str, int]) -> Dict[str, Dict[str, np.ndarray]]:
    p = FOLD_STATS_DIR / f"fold_{int(fold_id):03d}_stats.json"
    raw = json.load(open(p))
    if raw.get("normalization_policy") != "train_windows_only":
        raise ValueError(f"{p}: normalization_policy must be 'train_windows_only'")
    out = {}
    for m in MODALITIES:
        v = raw["modalities"][m]
        mean = np.asarray(v["mean"], np.float32)
        std = np.asarray(v["std"], np.float32)
        if mean.shape != (dims[m],):
            raise ValueError(f"fold {fold_id} {m}: stats shape {mean.shape} != {(dims[m],)}")
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0).astype(np.float32)
        out[m] = {"mean": mean, "std": std}
    return out


# ============================================================================
# 4. IN-MEMORY WINDOW STORE
# ============================================================================
def resolve_shard(path_like: str, root: Path) -> Path:
    p = Path(str(path_like))
    if p.exists():
        return p
    for cand in (root / "shards" / p.name, root / p.name, root / Path(str(path_like).replace("\\", "/")).name):
        if cand.exists():
            return cand
    # Windows paths in a CSV read on Linux: take the basename after the last separator.
    base = str(path_like).replace("\\", "/").split("/")[-1]
    cand = root / "shards" / base
    if cand.exists():
        return cand
    raise FileNotFoundError(f"cannot resolve shard {path_like} under {root}")


@dataclass
class WindowStore:
    """All windows of one export, held in RAM.

    X[m]: float32 (N, 500, C_m) — raw scale until normalize() is called.
    M[m]: uint8   (N, 500, C_m) — 1 = valid sample.
    meta: DataFrame aligned with the arrays (window_id, subject_id, trial_key, ...).
    """
    X: Dict[str, np.ndarray]
    M: Dict[str, np.ndarray]
    y_action: np.ndarray
    y_task: np.ndarray
    meta: pd.DataFrame
    normalized_with: Optional[str] = None
    # Soft supervision: share of ACTION samples in the window (0/1 for pure windows, in between for
    # rest<->action transitions) and the cued task that the action share belongs to.
    soft_a: Optional[np.ndarray] = None
    ktask: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.soft_a is None:
            self.soft_a = self.y_action.astype(np.float32)
        if self.ktask is None:
            self.ktask = self.y_task.astype(np.int64)

    def __len__(self) -> int:
        return len(self.y_task)

    def index_of(self, window_ids: Sequence[int]) -> np.ndarray:
        pos = pd.Series(np.arange(len(self.meta)), index=self.meta["window_id"].to_numpy())
        return pos.loc[list(window_ids)].to_numpy()

    def normalize(self, stats: Dict[str, Dict[str, np.ndarray]], tag: str) -> None:
        """Apply train-only fold statistics IN PLACE (raw -> z). Invalid samples -> 0."""
        if self.normalized_with is not None:
            raise RuntimeError(f"store already normalized with {self.normalized_with}")
        for m in MODALITIES:
            x = self.X[m]
            mean, std = stats[m]["mean"], stats[m]["std"]
            for s in range(0, len(x), 2048):  # chunked to bound peak memory
                blk = (x[s:s + 2048] - mean[None, None, :]) / std[None, None, :]
                np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                blk *= self.M[m][s:s + 2048]
                x[s:s + 2048] = blk
        self.normalized_with = tag


def load_main_store(sm: pd.DataFrame, dims: Dict[str, int], window_ids: Optional[Sequence[int]] = None,
                    verbose: bool = True) -> WindowStore:
    """Load every window referenced by the split map (or a subset) from the shards."""
    rows = sm.drop_duplicates("window_id")[["window_id", "subject_id", "trial_key", "trial_task", "trial",
                                            "y_action", "y_task", "shard_path", "shard_row"]].copy()
    if window_ids is not None:
        rows = rows[rows.window_id.isin(set(int(w) for w in window_ids))]
    rows = rows.sort_values("window_id").reset_index(drop=True)
    n = len(rows)
    X = {m: np.zeros((n, T_WIN, dims[m]), np.float32) for m in MODALITIES}
    M = {m: np.zeros((n, T_WIN, dims[m]), np.uint8) for m in MODALITIES}
    t0 = time.time()
    rows["_pos"] = np.arange(n)
    for i, (sp, g) in enumerate(rows.groupby("shard_path", sort=False), 1):
        p = resolve_shard(sp, PHASE5_ROOT)
        with np.load(p, allow_pickle=True) as z:
            r = g["shard_row"].to_numpy(np.int64)
            dst = g["_pos"].to_numpy(np.int64)
            if "window_id" in z.files:
                wid = z["window_id"][r]
                if not np.array_equal(wid.astype(np.int64), g["window_id"].to_numpy(np.int64)):
                    raise ValueError(f"{p.name}: window_id mismatch between split map and shard")
            for m in MODALITIES:
                xs = z[f"X_{m}"][r].astype(np.float32)
                ms = z[f"M_{m}"][r]
                if xs.shape[1:] != (T_WIN, dims[m]):
                    raise ValueError(f"{p.name} {m}: shape {xs.shape}; expected (N,500,{dims[m]})")
                X[m][dst] = xs
                M[m][dst] = (ms > 0.5).astype(np.uint8)
            ya, yt = z["y_action"][r].astype(np.int64), z["y_task"][r].astype(np.int64)
            if not np.array_equal(ya, (yt > 0).astype(np.int64)):
                raise ValueError(f"{p.name}: y_action != (y_task>0)")
        if verbose and i % 10 == 0:
            print(f"    loaded {i} shards, {time.time() - t0:.0f}s", flush=True)
    meta = rows.drop(columns=["shard_path", "shard_row", "_pos"]).reset_index(drop=True)
    if WINDOW_MANIFEST.exists():
        man = pd.read_csv(WINDOW_MANIFEST, usecols=lambda c: c in {
            "window_id", "start_idx", "end_idx", "start_s", "end_s", "action_frac", "cov_et", "et_valid_frac"})
        meta = meta.merge(man, on="window_id", how="left")
    meta["kind"] = "main"
    if verbose:
        gb = sum(a.nbytes for d in (X, M) for a in d.values()) / 1e9
        print(f"    {n} windows in RAM ({gb:.2f} GB) in {time.time() - t0:.0f}s", flush=True)
    return WindowStore(X, M, rows["y_action"].to_numpy(np.int64), rows["y_task"].to_numpy(np.int64), meta)


def load_extra_store(dims: Dict[str, int], subjects: Optional[Sequence[int]] = None,
                     root: Path = EXTRA_ROOT) -> Optional[WindowStore]:
    """Extra (skipped) windows written by v4_extra_windows.py; None when absent."""
    man_p = root / "extra_window_manifest.csv"
    if not man_p.exists():
        return None
    man = pd.read_csv(man_p)
    if subjects is not None:
        man = man[man.subject_id.isin(set(int(s) for s in subjects))]
    man = man.sort_values("window_id").reset_index(drop=True)
    n = len(man)
    if n == 0:
        return None
    X = {m: np.zeros((n, T_WIN, dims[m]), np.float32) for m in MODALITIES}
    M = {m: np.zeros((n, T_WIN, dims[m]), np.uint8) for m in MODALITIES}
    man["_pos"] = np.arange(n)
    for sp, g in man.groupby("shard_file", sort=False):
        with np.load(root / "shards" / sp, allow_pickle=True) as z:
            r = g["shard_row"].to_numpy(np.int64)
            dst = g["_pos"].to_numpy(np.int64)
            for m in MODALITIES:
                X[m][dst] = z[f"X_{m}"][r].astype(np.float32)
                M[m][dst] = (z[f"M_{m}"][r] > 0.5).astype(np.uint8)
    meta = man.drop(columns=["_pos"]).reset_index(drop=True)
    return WindowStore(X, M, meta["y_action"].to_numpy(np.int64), meta["y_task"].to_numpy(np.int64), meta,
                       soft_a=meta["action_frac"].to_numpy(np.float32), ktask=meta["trial_task"].to_numpy(np.int64))


def subset_store(st: WindowStore, keep) -> WindowStore:
    keep = np.asarray(keep)
    out = WindowStore({m: st.X[m][keep] for m in MODALITIES}, {m: st.M[m][keep] for m in MODALITIES},
                      st.y_action[keep], st.y_task[keep], st.meta[keep].reset_index(drop=True)
                      if keep.dtype == bool else st.meta.iloc[keep].reset_index(drop=True),
                      soft_a=st.soft_a[keep], ktask=st.ktask[keep])
    out.normalized_with = st.normalized_with
    return out


def concat_stores(a: WindowStore, b: WindowStore) -> WindowStore:
    """Append store b to store a (both must already be normalized with the same fold statistics)."""
    if a.normalized_with != b.normalized_with:
        raise ValueError(f"cannot concatenate stores normalized with {a.normalized_with} and {b.normalized_with}")
    st = WindowStore({m: np.concatenate([a.X[m], b.X[m]]) for m in MODALITIES},
                     {m: np.concatenate([a.M[m], b.M[m]]) for m in MODALITIES},
                     np.concatenate([a.y_action, b.y_action]), np.concatenate([a.y_task, b.y_task]),
                     pd.concat([a.meta, b.meta], ignore_index=True),
                     soft_a=np.concatenate([a.soft_a, b.soft_a]), ktask=np.concatenate([a.ktask, b.ktask]))
    st.normalized_with = a.normalized_with
    return st


def load_realmask_bank(root: Path = EXTRA_ROOT) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    p = root / "et_realmask_bank.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return z["time_mask"].astype(np.uint8), z["subject_id"].astype(np.int64)


# ============================================================================
# 5. BATCHING
# ============================================================================
def batch_from(store: WindowStore, idx: np.ndarray, device, X_override: Optional[Dict[str, np.ndarray]] = None,
               M_override: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, "torch.Tensor"]:
    """Gather rows idx into float tensors on `device`."""
    b: Dict[str, torch.Tensor] = {}
    Xs = X_override if X_override is not None else store.X
    Ms = M_override if M_override is not None else store.M
    for m in MODALITIES:
        b[f"X_{m}"] = torch.from_numpy(np.ascontiguousarray(Xs[m][idx])).to(device, non_blocking=True)
        b[f"M_{m}"] = torch.from_numpy(np.ascontiguousarray(Ms[m][idx])).to(device, non_blocking=True).float()
    b["y_action"] = torch.from_numpy(store.y_action[idx]).to(device)
    b["y_task"] = torch.from_numpy(store.y_task[idx]).to(device)
    b["a"] = torch.from_numpy(store.soft_a[idx].astype(np.float32)).to(device)
    b["ktask"] = torch.from_numpy(store.ktask[idx].astype(np.int64)).to(device)
    return b


def iter_index_batches(idx: np.ndarray, batch_size: int, shuffle: bool, rng: Optional[np.random.Generator] = None
                       ) -> Iterator[np.ndarray]:
    idx = np.asarray(idx)
    if shuffle:
        idx = idx[(rng or np.random.default_rng()).permutation(len(idx))]
    for s in range(0, len(idx), batch_size):
        yield idx[s:s + batch_size]


def class_weights(y: np.ndarray, n_cls: int, device) -> "torch.Tensor":
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (n_cls * cnt.clip(1)), 0.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


# ============================================================================
# 6. METRICS (v4_metrics.py: the earlier pipeline's functions, copied unchanged)
# ============================================================================
softmax_np = PL.softmax_np
evaluate_targets = PL.evaluate_targets
expected_calibration_error = PL.expected_calibration_error
brier_multiclass = PL.brier_multiclass
nll_np = PL.nll


def selection_score(m: Dict[str, float]) -> float:
    return 0.30 * m.get("action_balanced_accuracy", 0.0) + 0.70 * m.get("task6_balanced_accuracy", 0.0)


def holm(p: Sequence[float]) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    idx = np.where(ok)[0]
    pv = p[ok]
    order = np.argsort(pv)
    adj = np.maximum.accumulate(pv[order] * (len(pv) - np.arange(len(pv)))).clip(0, 1)
    res = np.empty_like(pv)
    res[order] = adj
    out[idx] = res
    return out


# ============================================================================
# 7. ARTIFACTS
# ============================================================================
SCALAR_SUFFIXES = ("balanced_accuracy", "macro_f1", "accuracy", "ece", "nll")


def fit_dir(model: str, fold_id: int, seed: int, root: Path = OUT_ROOT) -> Path:
    return Path(root) / model / f"fold_{int(fold_id):03d}_seed{int(seed)}"


def fit_done(model: str, fold_id: int, seed: int, root: Path = OUT_ROOT) -> bool:
    """Finished under the CURRENT contract (a fit from an older contract is redone, never mixed in)."""
    d = fit_dir(model, fold_id, seed, root)
    if not all((d / f).exists() for f in ("metrics.csv", "logits.npz", "DONE")):
        return False
    try:
        return str(pd.read_csv(d / "metrics.csv", usecols=["v4_contract"]).v4_contract.iloc[0]) == V4_CONTRACT_VERSION
    except Exception:
        return False


@dataclass
class FitWriter:
    """Collects every output of one (model, fold, seed) fit and writes it atomically.

    logits.npz  : <set>__<scenario>__task/action  (set = main | extra)
    diag.npz    : <set>__<scenario>__<name>       per-window diagnostics (model-specific)
    metrics.csv : one flat row with scalar metrics
    Labels are stored once per set; corruption never changes labels or order.
    """
    out_dir: Path
    model: str
    fold_id: int
    seed: int
    ids: Dict[str, np.ndarray] = field(default_factory=dict)
    labels: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    logits: Dict[str, np.ndarray] = field(default_factory=dict)
    diag: Dict[str, np.ndarray] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def register_set(self, name: str, window_ids: np.ndarray, y_action: np.ndarray, y_task: np.ndarray) -> None:
        self.ids[name] = np.asarray(window_ids, np.int64)
        self.labels[name] = (np.asarray(y_action, np.int16), np.asarray(y_task, np.int16))

    def add(self, set_name: str, scenario: str, action: np.ndarray, task: np.ndarray,
            y_action: np.ndarray, y_task: np.ndarray, diag: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, float]:
        ya, yt = self.labels[set_name]
        if not (np.array_equal(np.asarray(y_task, np.int16), yt) and np.array_equal(np.asarray(y_action, np.int16), ya)):
            raise RuntimeError(f"{self.model} f{self.fold_id} s{self.seed} {set_name}/{scenario}: label order changed")
        key = f"{set_name}__{scenario}"
        self.logits[f"{key}__task"] = task.astype(np.float32)
        self.logits[f"{key}__action"] = action.astype(np.float32)
        for k, v in (diag or {}).items():
            self.diag[f"{key}__{k}"] = np.asarray(v, np.float32)
        mm = evaluate_targets(action.astype(np.float64), task.astype(np.float64), ya.astype(np.int64), yt.astype(np.int64))
        prefix = "" if (set_name == "main" and scenario == "S0") else f"{set_name}_{scenario}_"
        for k, v in mm.items():
            if prefix == "" or k.endswith(SCALAR_SUFFIXES):
                self.metrics[prefix + k] = v
        return mm

    def finalize(self, record: Dict[str, Any]) -> Dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        rec = dict(record)
        rec.update(self.metrics)
        rec["v4_contract"] = V4_CONTRACT_VERSION
        store = {}
        for name, ids in self.ids.items():
            store[f"{name}__window_id"] = ids
            store[f"{name}__y_action"], store[f"{name}__y_task"] = self.labels[name]
        store.update(self.logits)
        tmp = self.out_dir / "logits.tmp.npz"
        np.savez_compressed(tmp, **store)
        tmp.replace(self.out_dir / "logits.npz")
        if self.diag:
            tmp = self.out_dir / "diag.tmp.npz"
            np.savez_compressed(tmp, **self.diag)
            tmp.replace(self.out_dir / "diag.npz")
        pd.DataFrame([rec]).to_csv(self.out_dir / "metrics.csv", index=False)
        (self.out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        return rec


def collect_metrics(root: Path = OUT_ROOT) -> pd.DataFrame:
    rows = []
    for p in Path(root).glob("*/fold_*_seed*/metrics.csv"):
        if (p.parent / "DONE").exists():
            try:
                rows.append(pd.read_csv(p).iloc[0].to_dict())
            except Exception as e:  # pragma: no cover
                print("WARN unreadable", p, e)
    return pd.DataFrame(rows)


__all__ = [n for n in dir() if not n.startswith("_")]
