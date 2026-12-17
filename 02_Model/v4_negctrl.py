"""
STEP 5d — negative control for the evaluation protocol: how optimistic would a leaky split look?

For each LOSO fold, the held-out subject's windows are split into two halves and ONE half is added to the
training data of the same V4 (seed 42, identical TrainCfg, same validation subject for early stopping):

  trial    half of the subject's trials (stratified by trial class). Subject-dependent, but no window of a
           test trial is ever trained on.
  window   a random half of the subject's windows (stratified by class). Neighbouring windows overlap by
           88 % (500-sample windows, 62-sample stride), so near-copies of every test window are trained on:
           the window-level random split of many earlier EEG/EMG papers.

The LOSO model of the same fold (its saved logits) is scored on exactly the same test windows, so
    trial  - LOSO   = what it is worth to have seen this person before (calibration data)
    window - LOSO   = that, plus window leakage = the optimistic bias that the subject-level protocol removes

    python v4_negctrl.py --array-index $SLURM_ARRAY_TASK_ID        # one fold per array task (after training)
Output: <OUT_ROOT>/_negctrl/fold_XXX.csv (one row per protocol x scored model)
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

import v4_common as C
import v4_train as TR

MODEL, SEED = "V4", 42


def halves(meta: pd.DataFrame, fold: int):
    """Boolean 'goes to training' masks over the held-out subject's windows: (trial split, window split)."""
    rng = np.random.default_rng(C.stable_seed("negctrl", fold))
    tk = meta.trial_key.astype(str).to_numpy()
    trials = meta.groupby("trial_key").trial_task.first()
    train_trials = []
    for _, g in trials.groupby(trials):
        keys = np.array(sorted(g.index.astype(str)))
        rng.shuffle(keys)
        train_trials += list(keys[: len(keys) // 2])
    trial_mask = np.isin(tk, train_trials)
    y = meta.y_task.to_numpy()
    window_mask = np.zeros(len(meta), bool)
    for k in np.unique(y):
        pos = np.where(y == k)[0]
        rng.shuffle(pos)
        window_mask[pos[: len(pos) // 2]] = True
    return trial_mask, window_mask


def scores(logits: np.ndarray, y: np.ndarray) -> dict:
    pred = logits.argmax(1)
    return {"bacc": float(balanced_accuracy_score(y, pred)), "acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(6)), zero_division=0))}


def run(fold: int, device, root: Path, out_dir: Path, cfg, limit_batches=None, limit_windows=None) -> None:
    out = out_dir / f"fold_{fold:03d}.csv"
    if out.exists():
        print(f"[skip] {out} exists")
        return
    ref = C.fit_dir(MODEL, fold, SEED, root) / "logits.npz"
    if not ref.exists():
        raise SystemExit(f"[fold {fold}] LOSO reference {ref} missing - run the training (Step 4) first")
    fd = TR.load_fold(fold, eval_cache=False, limit_windows=limit_windows)
    meta = fd.test_meta
    with np.load(ref) as z:
        wid, L_loso = z["main__window_id"], z["main__S0__task"]
    pos = pd.Series(np.arange(len(wid)), index=wid).reindex(meta.window_id.to_numpy())
    if pos.isna().any():
        raise SystemExit(f"[fold {fold}] LOSO logits do not cover the test windows (different data?)")
    L_loso = L_loso[pos.to_numpy(int)]
    y, ya = meta.y_task.to_numpy(), meta.y_action.to_numpy()
    subj = int(fd.subjects["test"][0])
    trial_mask, window_mask = halves(meta, fold)
    rows, t0 = [], time.time()
    for proto, to_train in (("trial", trial_mask), ("window", window_mask)):
        tr_idx = np.concatenate([fd.train_index(MODEL), fd.idx["test"][to_train]])
        model, info = TR.fit_model(MODEL, SEED, fd, device, cfg, limit_batches, train_idx=tr_idx)
        ev = ~to_train
        X = {m: fd.test_X[m][ev] for m in C.MODALITIES}
        M = {m: fd.test_M[m][ev] for m in C.MODALITIES}
        _, T, _ = TR.predict(model, X, M, ya[ev], y[ev], device, cfg, want_diag=False)
        for scored, logits in ((f"{proto}_split", T), ("LOSO", L_loso[ev])):
            rows.append({"fold": fold, "subject": subj, "protocol": proto, "scored_model": scored,
                         "n_added_train_windows": int(to_train.sum()), "n_test_windows": int(ev.sum()),
                         "n_test_trials": int(meta.trial_key[ev].nunique()),
                         "best_epoch": info["best"]["epoch"] if scored != "LOSO" else np.nan,
                         "limit_batches": limit_batches or 0, **scores(logits, y[ev])})
        print(f"[fold {fold}] {proto} split: BAcc {rows[-2]['bacc']:.3f} vs LOSO {rows[-1]['bacc']:.3f} on the same "
              f"{int(ev.sum())} windows | {time.time() - t0:.0f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--array-index", type=int, default=None)
    ap.add_argument("--root", default=str(C.OUT_ROOT), help="results folder with the trained V4 fits")
    ap.add_argument("--out", default=None, help="default <root>/_negctrl")
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="quick test only")
    ap.add_argument("--limit-train-batches", type=int, default=None, help="quick test only")
    ap.add_argument("--limit-windows", type=int, default=None, help="quick test only")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = Path(args.out) if args.out else root / "_negctrl"
    cfg = TR.CFG if not args.epochs else replace(TR.CFG, epochs=args.epochs)
    device = torch.device(args.device) if args.device else C.device_auto()
    folds = C.all_folds(C.load_split_map())
    todo = [folds[args.array_index]] if args.array_index is not None else ([args.fold] if args.fold else folds)
    for f in todo:
        run(f, device, root, out_dir, cfg, args.limit_train_batches, args.limit_windows)


if __name__ == "__main__":
    main()
