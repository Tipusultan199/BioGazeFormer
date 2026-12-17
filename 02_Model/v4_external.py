"""
STEP 5 — test on the 8 unseen participants with the frozen fold models.

The 8 participants (Sub-1, 10, 11, 12, 15, recorded earlier, and Sub-34, 35, 37, recorded after the model was
frozen) never took part in training. Sub-13 and Sub-38 were recorded but are excluded by design: their eye
tracking was never imported from the phone (an acquisition failure). This script records, for every window,
each model's prediction, confidence and (for V4 and TMC) per-sensor reliability.

Each fold model normalizes the raw windows with ITS OWN training-fold statistics (exactly as during LOSO);
member outputs are averaged (logits for V4/TMC are log-evidence, so the average is a geometric mean of alpha).

    python v4_external.py                    # every comparison model, seed 42 of every fold, the 8 participants
    python v4_external.py --models V4 --seeds 42,43

EXTERNAL_ROOT (config.py) = the preprocessing output Phase5_Output/_dataset_v1_adaptation/phase5A_adaptation_supervised:
    exports_v1_adaptation_K5_Sub-XX/{calibration,adaptation_test}/shard_*.npz   (raw scale)
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

import v4_common as C
import v4_train as TR

_DEF_EXT = C.EXTERNAL_ROOT


def _names(a) -> List[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(a).reshape(-1)]


def load_external(root: Path, dims: Dict[str, int], subjects: List[int]) -> C.WindowStore:
    schema = C.load_feature_schema()
    files = []
    for s in subjects:
        files += sorted(glob.glob(str(root / f"exports_*_Sub-{int(s):02d}" / "*" / "shard_*.npz")))
    if not files:
        raise FileNotFoundError(f"no external shards for subjects {subjects} under {root}")
    X = {m: [] for m in C.MODALITIES}
    M = {m: [] for m in C.MODALITIES}
    metas = []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            for m in C.MODALITIES:
                src = _names(z[f"{m}_ch"]) if f"{m}_ch" in z.files else schema[m]
                x, mm = z[f"X_{m}"].astype(np.float32), z[f"M_{m}"].astype(np.float32)
                if src != schema[m]:                       # align by NAME, never by position
                    idx = {c: i for i, c in enumerate(src)}
                    xa = np.zeros((x.shape[0], x.shape[1], dims[m]), np.float32)
                    ma = np.zeros_like(xa)
                    for j, c in enumerate(schema[m]):
                        if c in idx:
                            xa[:, :, j], ma[:, :, j] = x[:, :, idx[c]], mm[:, :, idx[c]]
                    x, mm = xa, ma
                if m == "ET":
                    # Channels 27-32 (Distance/Camera) never contain data in this dataset and were always
                    # absent in training; the reduced live-ET export fills them with fake constants
                    # (0.4/0.5/0.6/20). Treat them as absent, exactly as in training. Real failures
                    # (weak EMG, missing real ET channels, stuck pupil) are left untouched.
                    ph = [j for j in range(dims["ET"]) if j not in C.ET_REAL]
                    n_fake = int((mm[:, :, ph].reshape(len(mm), -1).max(1) > 0).sum())
                    if n_fake:
                        print(f"  {Path(f).parent.parent.name}/{Path(f).name}: {n_fake} windows had placeholder ET "
                              f"constants -> set absent")
                    x[:, :, ph] = 0.0
                    mm[:, :, ph] = 0.0
                X[m].append(np.where(mm > 0, x, 0.0).astype(np.float32))
                M[m].append((mm > 0.5).astype(np.uint8))
            n = len(z["y_task"])
            md = {"subject_id": z["subject_id"].astype(int), "trial_key": _names(z["trial_key"]),
                  "y_task": z["y_task"].astype(int), "y_action": z["y_action"].astype(int),
                  "split": _names(z["split"]) if "split" in z.files else [Path(f).parent.name] * n}
            for k in ("active_frac", "et_cov", "dist_to_onset_s", "start_idx", "center_time_s"):
                if k in z.files:
                    md[k] = z[k]
            md["ext_window_id"] = _names(z["window_id"]) if "window_id" in z.files else [f"{Path(f).stem}_{i}" for i in range(n)]
            metas.append(pd.DataFrame(md))
    meta = pd.concat(metas, ignore_index=True)
    meta["window_id"] = np.arange(len(meta))
    st = C.WindowStore({m: np.concatenate(X[m]) for m in C.MODALITIES}, {m: np.concatenate(M[m]) for m in C.MODALITIES},
                       meta.y_action.to_numpy(np.int64), meta.y_task.to_numpy(np.int64), meta)
    print(f"external windows: {len(meta)} | per subject: {meta.subject_id.value_counts().sort_index().to_dict()}")
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", default=str(_DEF_EXT))
    ap.add_argument("--models", default="V4,TMC_CT,MeanFusion_CT,LateFusion_CT,GatedFusion_CT,EarlyFusion_CT,EMG_ET_CT")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--subjects", default="1,10,11,12,15,34,35,37", help="the 8 unseen participants (Sub-13 and Sub-38 excluded by design)")
    ap.add_argument("--root", default=str(C.OUT_ROOT))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    device = torch.device(args.device) if args.device else C.device_auto()
    dims = C.get_dims()
    raw = load_external(Path(args.external), dims, [int(s) for s in args.subjects.split(",") if s.strip()])
    folds = C.all_folds(C.load_split_map())
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for name in [s.strip() for s in args.models.split(",") if s.strip()]:
        acc = {"task": 0.0, "action": 0.0}
        diag_sum: Dict[str, np.ndarray] = {}
        n_mem, t0 = 0, time.time()
        for f in folds:
            stats = C.load_fold_stats(f, dims)
            Xn = {}
            for m in C.MODALITIES:
                x = (raw.X[m] - stats[m]["mean"][None, None, :]) / stats[m]["std"][None, None, :]
                Xn[m] = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) * raw.M[m]
            for s in seeds:
                p = C.fit_dir(name, f, s, root) / "model.pt"
                if not p.exists():
                    continue
                model = TR.build_model(name, dims).to(device)
                model.load_state_dict(torch.load(p, map_location=device))
                A, T, DG = TR.predict(model, Xn, raw.M, raw.y_action, raw.y_task, device, want_diag=TR.has_diag(name))
                acc["task"] = acc["task"] + T
                acc["action"] = acc["action"] + A
                for k in ("r", "u_view", "u", "u_sensor", "diss6"):
                    if k in DG:
                        diag_sum[k] = diag_sum.get(k, 0.0) + DG[k]
                n_mem += 1
                del model
        if n_mem == 0:
            print(f"[skip] {name}: no model.pt found under {root}")
            continue
        T = acc["task"] / n_mem
        Tz = T - T.max(1, keepdims=True)
        P = np.exp(Tz) / np.exp(Tz).sum(1, keepdims=True)
        df = raw.meta.copy()
        df["model"], df["n_members"] = name, n_mem
        df["pred"], df["conf"] = P.argmax(1), P.max(1)
        for k in range(6):
            df[f"p{k}"] = P[:, k]
        if "r" in diag_sum:
            r = diag_sum["r"] / n_mem
            for j, m in enumerate(C.MODALITIES):
                df[f"r_{m}"] = r[:, j]
        if "u_view" in diag_sum:
            uv = diag_sum["u_view"] / n_mem
            for j, m in enumerate(C.MODALITIES):
                df[f"r_{m}"] = 1.0 - uv[:, j]
        for k in ("u", "u_sensor", "diss6"):
            if k in diag_sum:
                df[k] = diag_sum[k] / n_mem
        rows.append(df)
        acc_sub = df.assign(ok=df.pred == df.y_task).groupby("subject_id").ok.mean().round(3).to_dict()
        print(f"{name}: {n_mem} members, {time.time() - t0:.0f}s | window accuracy per subject {acc_sub}")
    if rows:
        outp = root / "_external"
        outp.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).to_csv(outp / "external_windows.csv", index=False)
        print("wrote", outp / "external_windows.csv")


if __name__ == "__main__":
    main()
