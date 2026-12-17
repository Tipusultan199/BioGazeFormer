"""
STEP 1 — export the windows Phase 5 skipped, plus trial timing and real ET dropout masks.

Phase 5 dropped two kinds of candidate windows (see phase5_skipped_windows.csv):
  * mixed_transition_action_frac  -> the person is switching rest <-> movement.
    The quality checks ran BEFORE the transition check, so every one of these
    windows passed all sensor-quality checks: clean sensors, changing intent.
  * low_et_coverage                -> real eye-tracker loss with true labels.

This script cuts exactly those windows from the same Phase-4 caches with the
same slicing, channel alignment and masking as Phase 5, and writes:

  EXTRA_ROOT/
    shards/extra_shard_00000.npz ...   same array keys as the main Phase-5 shards
    extra_window_manifest.csv          one row per extra window (ids start at 10,000,000)
    trial_timing.csv                   movement onset/offset for EVERY trial
    et_realmask_bank.npz               real ET time-validity patterns (low-ET windows)
    extra_summary.json

In every fold, the transition windows of the training subjects are added to
training with mixture targets (v4_train.py; --no-transition-training turns this
off). The held-out subject's transition windows and all real low-ET windows are
used only for testing. Raw scale, like the main shards; the fold statistics are
applied at load time.

Usage
    python v4_extra_windows.py                 # full export (CPU, ~30-60 min on HPC)
    python v4_extra_windows.py --limit-trials 20 --out /tmp/extra_smoke   # smoke test
    python v4_extra_windows.py                 # caches re-rooted under PHASE4_CACHE_ROOT (config.py)
    CACHE_REMAP="/old/prefix=>/new/prefix" python v4_extra_windows.py   # only for another folder layout
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import v4_common as C

EXTRA_ID_OFFSET = 10_000_000
WIN = 500


def _decode(arr) -> List[str]:
    a = np.asarray(arr).reshape(-1)
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def _align(X: np.ndarray, M: np.ndarray, src: List[str], canon: List[str]):
    out_x = np.zeros((X.shape[0], len(canon)), np.float32)
    out_m = np.zeros((M.shape[0], len(canon)), np.float32)
    idx = {c: i for i, c in enumerate(src)}
    for j, c in enumerate(canon):
        if c in idx:
            out_x[:, j] = X[:, idx[c]]
            out_m[:, j] = M[:, idx[c]]
    return out_x, out_m


def _resolve_cache(p: str) -> Path:
    q = Path(p)
    if q.exists():
        return q
    remap = os.environ.get("CACHE_REMAP", "")
    if "=>" in remap:
        old, new = remap.split("=>", 1)
        cand = Path(p.replace(old, new).replace("\\", "/"))
        if cand.exists():
            return cand
    # The manifests store the path the caches had when Phase 3/4 ran; re-root it under the preprocessing
    # output folder of config.py (PHASE4_CACHE_ROOT = <preprocessing output>/Phase2A_Output).
    parts = p.replace("\\", "/").split("/")
    if "_phase2A_publication_ready" in parts:
        cand = Path(C.CONFIG.PHASE4_CACHE_ROOT).joinpath(*parts[parts.index("_phase2A_publication_ready"):])
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Phase-4 cache not found: {p}  (check PHASE4_CACHE_ROOT in config.py, "
                            "or set CACHE_REMAP='old=>new')")


def _onset_offset(label_action: np.ndarray, t: np.ndarray):
    act = np.where(label_action > 0.5)[0]
    if len(act) == 0:
        return np.nan, np.nan
    return float(t[act[0]]), float(t[act[-1]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.EXTRA_ROOT))
    ap.add_argument("--limit-trials", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "extra_window_manifest.csv").exists() and not args.overwrite:
        print(f"[skip] {out} already has an export. Use --overwrite to rebuild.")
        return
    (out / "shards").mkdir(parents=True, exist_ok=True)

    schema = C.load_feature_schema()
    canon_et = schema["ET"]
    C.check_et_schema()
    sk = pd.read_csv(C.SKIPPED_WINDOWS, low_memory=False)
    sk = sk[sk.skip_reason.astype(str).str.startswith(("mixed_transition", "low_et_coverage"))].copy()
    sk["kind"] = np.where(sk.skip_reason.str.startswith("mixed"), "transition", "low_et")
    man = pd.read_csv(C.WINDOW_MANIFEST, low_memory=False)
    # Every trial: the union of trials that have kept or skipped windows.
    trials = pd.concat([man[["trial_key", "output_npz", "subject_id", "trial_task", "trial"]],
                        sk[["trial_key", "output_npz", "subject_id", "trial_task", "trial"]]]
                       ).drop_duplicates("trial_key").sort_values(["subject_id", "trial_key"]).reset_index(drop=True)
    if args.limit_trials:
        trials = trials.head(int(args.limit_trials))
        sk = sk[sk.trial_key.isin(set(trials.trial_key))]
    print(f"trials: {len(trials)} | extra windows to export: {len(sk)} "
          f"({(sk.kind == 'transition').sum()} transition, {(sk.kind == 'low_et').sum()} low_et)")

    by_trial = {k: g for k, g in sk.groupby("trial_key")}
    buf: Dict[str, list] = {k: [] for k in ("X_EEG", "M_EEG", "X_EMG", "M_EMG", "X_ET", "M_ET", "ET_valid",
                                           "y_action", "y_task", "window_id", "subject_id")}
    rows, timing, bank_m, bank_s, bank_cov = [], [], [], [], []
    shard_i, next_id, t0 = 0, EXTRA_ID_OFFSET, time.time()

    def flush():
        nonlocal shard_i
        if not buf["window_id"]:
            return
        name = f"extra_shard_{shard_i:05d}.npz"
        payload = {k: np.stack(v) if k.startswith(("X_", "M_", "ET_")) else np.asarray(v) for k, v in buf.items()}
        for k in ("X_EEG", "X_EMG", "X_ET"):
            payload[k] = payload[k].astype(np.float32)
        for k in ("M_EEG", "M_EMG", "M_ET"):
            payload[k] = (payload[k] > 0.5).astype(np.uint8)
        np.savez_compressed(out / "shards" / name, **payload)
        for v in buf.values():
            v.clear()
        shard_i += 1

    for ti, tr in trials.iterrows():
        p = _resolve_cache(str(tr.output_npz))
        with np.load(p, allow_pickle=True) as z:
            c = {k: z[k] for k in z.files}
        t = np.asarray(c["t"], float)
        la = np.asarray(c["label_action"]).reshape(-1).astype(float)
        tt = np.asarray(c["task_target"]).reshape(-1).astype(int)
        onset, offset = _onset_offset(la, t)
        timing.append({"trial_key": tr.trial_key, "subject_id": int(tr.subject_id), "trial_task": int(tr.trial_task),
                       "trial": int(tr.trial), "n_samples": len(t), "t0_s": float(t[0]),
                       "onset_s": onset, "offset_s": offset, "duration_s": float(t[-1] - t[0])})
        g = by_trial.get(tr.trial_key)
        if g is None:
            continue
        EEG, EEGm = np.asarray(c["EEG"], np.float32), np.asarray(c["EEG_mask"], np.float32)
        EMG, EMGm = np.asarray(c["EMG_env"], np.float32), np.asarray(c["EMG_mask"], np.float32)
        ET, ETm = _align(np.asarray(c["ET"], np.float32), np.asarray(c["ET_mask"], np.float32),
                         _decode(c["ET_ch"]), canon_et)
        etv = np.asarray(c["ET_valid"])
        etv = (np.nanmean(etv.astype(float), axis=1) if etv.ndim == 2 else etv.reshape(-1)).astype(np.float32)
        for _, w in g.iterrows():
            s, e = int(w.start_idx), int(w.end_idx)
            if e - s != WIN or e > len(t):
                continue
            xe, me = EEG[s:e], EEGm[s:e]
            xm, mm = EMG[s:e], EMGm[s:e]
            xt, mt = ET[s:e], ETm[s:e]
            la_w = la[s:e]
            action_frac = float(np.mean(la_w > 0.5))
            y_action = int(action_frac >= 0.5)
            pos = tt[s:e][la_w > 0.5]
            pos = pos[pos > 0]
            y_task = int(np.bincount(pos).argmax()) if (y_action and len(pos)) else 0
            if y_action and y_task == 0:
                y_action = 0
            wid = next_id
            next_id += 1
            buf["X_EEG"].append(np.where(me > 0, xe, 0.0))
            buf["M_EEG"].append(me)
            buf["X_EMG"].append(np.where(mm > 0, xm, 0.0))
            buf["M_EMG"].append(mm)
            buf["X_ET"].append(np.where(mt > 0, xt, 0.0))
            buf["M_ET"].append(mt)
            buf["ET_valid"].append(etv[s:e])
            buf["y_action"].append(y_action)
            buf["y_task"].append(y_task)
            buf["window_id"].append(wid)
            buf["subject_id"].append(int(tr.subject_id))
            cov_et = float(mt.mean())
            center = float(t[s] + (t[e - 1] - t[s]) / 2)
            rows.append({"window_id": wid, "shard_file": f"extra_shard_{shard_i:05d}.npz",
                         "shard_row": len(buf["window_id"]) - 1, "subject_id": int(tr.subject_id),
                         "trial_key": tr.trial_key, "trial_task": int(tr.trial_task), "trial": int(tr.trial),
                         "start_idx": s, "end_idx": e, "start_s": float(t[s]), "end_s": float(t[e - 1]),
                         "center_s": center, "rel_center_s": center - onset if np.isfinite(onset) else np.nan,
                         "y_action": y_action, "y_task": y_task, "action_frac": action_frac,
                         "is_transition": int(0.10 <= action_frac <= 0.90), "kind": w.kind,
                         "skip_reason": str(w.skip_reason), "cov_eeg": float(me.mean()),
                         "cov_emg": float(mm.mean()), "cov_et": cov_et,
                         "et_valid_frac": float(np.mean(etv[s:e] > 0.5))})
            if w.kind == "low_et":
                tm = (mt[:, :27].sum(axis=1) > 0).astype(np.uint8)
                bank_m.append(tm)
                bank_s.append(int(tr.subject_id))
                bank_cov.append(float(tm.mean()))
            if len(buf["window_id"]) >= args.shard_size:
                flush()
        if (ti + 1) % 100 == 0:
            print(f"  [{ti + 1}/{len(trials)}] trials, {len(rows)} windows, {time.time() - t0:.0f}s", flush=True)
    flush()

    mf = pd.DataFrame(rows)
    mf.to_csv(out / "extra_window_manifest.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "trial_timing.csv", index=False)
    if bank_m:
        np.savez_compressed(out / "et_realmask_bank.npz", time_mask=np.stack(bank_m),
                            subject_id=np.asarray(bank_s), coverage=np.asarray(bank_cov, np.float32))
    summ = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "phase5_root": str(C.PHASE5_ROOT),
        "n_trials": int(len(trials)), "n_extra_windows": int(len(mf)),
        "by_kind": mf.kind.value_counts().to_dict() if len(mf) else {},
        "n_subjects": int(mf.subject_id.nunique()) if len(mf) else 0,
        "n_bank_masks": len(bank_m), "id_offset": EXTRA_ID_OFFSET,
        "labels": "y_action = action_frac>=0.5; y_task = mode of task_target over action samples",
        "use": "evaluation only, held-out subject of each fold",
    }
    json.dump(summ, open(out / "extra_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
