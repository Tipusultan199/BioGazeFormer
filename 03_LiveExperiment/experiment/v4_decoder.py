"""v4_decoder.py -- the V4 model (reliability-discounted evidential fusion) as a live intent decoder.

Drop-in for predict.IntentDecoder: the same raw windows from the validated chain go in, the same
per-window IntentState comes out, so decide(), the console and windows.csv work unchanged. Each
state also carries V4's own readouts:

    sensor_flag  1 - min r over the sensors that are present   ("a sensor is failing")
    intent_flag  dissonance of the fused belief (diss6)         ("intent unclear or changing")
    u_sensor     uncertainty caused by unreliable sensors
    conflict     disagreement between the sensors
    vacuity      total lack of evidence

Exactly as in the paper's external test:
* every fold model normalises the raw window with ITS OWN training-fold statistics, the ones it was
  trained with (model/weights/fold_stats);
* the members' log-evidence (V4's "task" output) is averaged before the softmax.

    from v4_decoder import V4IntentDecoder
    dec = V4IntentDecoder(folds=[1, 2, 3])        # or folds=None for all 22 fold models
    states = dec.predict(X, M)                     # X[m], M[m]: (N, 500, C_m) raw windows
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from decision import IntentState, _softmax

REPO = Path(__file__).resolve().parents[1]
V4_CODE = REPO / "model"                          # v4_common.py, v4_models.py, v4_train.py, ...
WEIGHTS = V4_CODE / "weights"                     # trained fold models, their statistics, the channel schema
DEFAULT_V4_MODELS = WEIGHTS / "V4"
DEFAULT_V4_STATS = WEIGHTS / "fold_stats"
MODALITIES = ("EEG", "EMG", "ET")


@dataclass
class V4IntentState(IntentState):
    """IntentState plus V4's cause-aware readouts (all per window, ensemble means)."""
    sensor_flag: float = 0.0
    intent_flag: float = 0.0
    u_sensor: float = 0.0
    conflict: float = 0.0
    vacuity: float = 0.0
    absent: str = ""            # sensors with no data in this window, e.g. "EMG"


def _import_v4():
    # v4_common reads the channel schema from $PHASE5_ROOT/phase5_feature_schema.json
    os.environ.setdefault("PHASE5_ROOT", str(WEIGHTS))
    if str(V4_CODE) not in sys.path:
        sys.path.insert(0, str(V4_CODE))
    import v4_common as C       # noqa: E402
    import v4_train as TR       # noqa: E402  (model registry + build_model)
    return C, TR


def _load_stats(path: Path, dims: Dict[str, int]):
    """Same rules as v4_common.load_fold_stats, but from the given folder."""
    raw = json.loads(path.read_text())
    if raw.get("normalization_policy") != "train_windows_only":
        raise ValueError(f"{path}: normalization_policy must be 'train_windows_only'")
    out = {}
    for m in MODALITIES:
        v = raw["modalities"][m]
        mean = np.asarray(v["mean"], np.float32)
        std = np.asarray(v["std"], np.float32)
        if mean.shape != (dims[m],):
            raise ValueError(f"{path.name} {m}: stats shape {mean.shape} != {(dims[m],)}")
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0).astype(np.float32)
        out[m] = (mean, std)
    return out


class V4IntentDecoder:
    """Loads V4 fold models (one seed) and turns raw windows into intent states."""

    def __init__(self, model_dir=DEFAULT_V4_MODELS, stats_dir=DEFAULT_V4_STATS,
                 folds: Optional[Sequence[int]] = None, seed: int = 42, device: str = "cpu",
                 temperature: float = 1.0):
        C, TR = _import_v4()
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.dims = C.get_dims()
        self.model_name = "V4"
        self.members: List[dict] = []
        for d in sorted(Path(model_dir).glob(f"fold_*_seed{seed}")):
            fold = int(d.name.split("_")[1])
            if folds and fold not in folds:
                continue
            ckpt, sp = d / "model.pt", Path(stats_dir) / f"fold_{fold:03d}_stats.json"
            if not ckpt.is_file() or not sp.is_file():
                continue
            model = TR.build_model("V4", self.dims).to(self.device)
            model.load_state_dict(torch.load(ckpt, map_location=self.device))
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.members.append({"fold": fold, "model": model, "stats": _load_stats(sp, self.dims)})
        if not self.members:
            raise FileNotFoundError(f"no V4 models under {model_dir} (seed {seed}) with stats in {stats_dir}")

    def __repr__(self):
        return (f"V4IntentDecoder({len(self.members)} members, folds "
                f"{[m['fold'] for m in self.members]}, T={self.temperature:.3f}, device={self.device})")

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def member_outputs(self, X: Dict[str, np.ndarray], M: Dict[str, np.ndarray], batch: int = 256):
        """Per-member raw outputs for N windows, plus which sensors are present per window."""
        n = len(X["EEG"])
        present = np.stack([M[m].reshape(n, -1).any(1) for m in MODALITIES], 1)
        per = []
        for mem in self.members:
            acc: Dict[str, list] = {}
            for i in range(0, n, batch):
                sl = slice(i, min(i + batch, n))
                b = {}
                for m in MODALITIES:
                    mean, std = mem["stats"][m]
                    mm = M[m][sl].astype(np.float32)
                    x = (X[m][sl].astype(np.float32) - mean[None, None, :]) / std[None, None, :]
                    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) * mm
                    b[f"X_{m}"] = torch.from_numpy(x.astype(np.float32)).to(self.device)
                    b[f"M_{m}"] = torch.from_numpy(mm).to(self.device)
                o = mem["model"](b, diagnostics=True)
                dg = o["diag"]
                bs = sl.stop - sl.start
                for k, v in (("task", o["task"]), ("action", o["action"]), ("r", dg["r"]), ("u", dg["u"]),
                             ("u_sensor", dg["u_sensor"]), ("diss6", dg["diss6"]), ("conflict", dg["conflict"])):
                    acc.setdefault(k, []).append(v.float().cpu().numpy().reshape(bs, -1))
            per.append({"fold": mem["fold"], **{k: np.concatenate(v) for k, v in acc.items()}})
        return per, present

    def states_from(self, per, present, folds: Optional[Sequence[int]] = None,
                    commit_confidence=0.60, commit_margin=0.20) -> List[V4IntentState]:
        """Ensemble states from member outputs; `folds` selects a subset without recomputing."""
        sel = [p for p in per if not folds or p["fold"] in folds]
        if not sel:
            raise ValueError(f"no members for folds {folds}")
        mean = {k: np.mean([p[k] for p in sel], 0) for k in ("task", "r", "u", "u_sensor", "diss6", "conflict")}
        p = _softmax(mean["task"] / self.temperature)
        srt = np.sort(p, axis=1)
        conf, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
        ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(p.shape[1])
        r = mean["r"]
        states = []
        for i in range(len(p)):
            pres = present[i]
            sflag = float(1.0 - r[i][pres].min()) if pres.any() else 0.0
            states.append(V4IntentState(
                posterior=p[i], p_action=float(1.0 - p[i, 0]), label=int(p[i].argmax()),
                confidence=float(conf[i]), margin=float(margin[i]), entropy=float(ent[i]),
                reliability=r[i], commit=bool(conf[i] >= commit_confidence and margin[i] >= commit_margin),
                sensor_flag=sflag, intent_flag=float(mean["diss6"][i, 0]), u_sensor=float(mean["u_sensor"][i, 0]),
                conflict=float(mean["conflict"][i, 0]), vacuity=float(mean["u"][i, 0]),
                absent="/".join(m for m, ok in zip(MODALITIES, pres) if not ok)))
        return states

    def predict(self, X, M, commit_confidence=0.60, commit_margin=0.20, batch: int = 256) -> List[V4IntentState]:
        """Per-window intent states (same call as predict.IntentDecoder.predict)."""
        per, present = self.member_outputs(X, M, batch)
        return self.states_from(per, present, None, commit_confidence, commit_margin)


class V4System:
    """What realtime_app.Decoder expects: an object with a `.decoder`."""

    def __init__(self, **kw):
        import time
        t = time.time()
        self.decoder = V4IntentDecoder(**kw)
        self.load_seconds = round(time.time() - t, 2)

    def __repr__(self):
        return f"V4System({self.decoder!r}, loaded in {self.load_seconds}s)"
