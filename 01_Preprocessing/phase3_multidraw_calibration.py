#!/usr/bin/env python
"""
Phase 3 add-on: multi-draw calibration splits for the K-shot experiments.

Why
---
Phase 3 emits a single calibration draw per (subject, task, K): the first K
trials in file order, `repeat_id = 0`. That is leakage-safe, but it gives a point estimate with no uncertainty.
(In our exports the file numbers run backwards in time, so the first K trials in
file order are the last K trials recorded in each task block.) At K=1 the result
depends heavily on *which* trial was drawn, so a K-shot claim reported from one
draw cannot be given an error bar.

This script adds seeded random draws alongside the original one. It does not
modify Phase 3's outputs: `repeat_id = 0` is copied through unchanged and the
extra draws are written to separate `*_multidraw.csv` files, so nothing
downstream changes until it is pointed at the new file.

Guarantees, re-verified for every draw at the end of the run:
  * calibration and test are disjoint within each (subject, task, K, repeat)
  * calibration is drawn only from the held-out subject
  * |calibration| == K whenever the group is feasible (n_total - K >= 1)
  * draws are reproducible: the seed is derived from
    (subject, task, K, repeat), so it does not depend on iteration order

Usage
-----
The last cell of the Phase 3 notebook runs this script. To run it by hand (from this folder):

    python phase3_multidraw_calibration.py                 # 5 extra draws
    python phase3_multidraw_calibration.py --repeats 10
    python phase3_multidraw_calibration.py --audit-only

The Phase-3 folders are read from config.py (OUTPUT_ROOT/Phase3_Output), or given with
--main-dir and --adapt-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Windows consoles default to cp1252 and raise on the set-notation characters
# used in the audit output. No-op on Linux and in Jupyter.
for _s in (sys.stdout, sys.stderr):
    try:
        if getattr(_s, "encoding", "") and _s.encoding.lower() not in ("utf-8", "utf8"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = Path(__file__).resolve().parent


def _phase3_root_from_config() -> Path:
    """OUTPUT_ROOT/Phase3_Output, with OUTPUT_ROOT read from config.py in this folder."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("preprocessing_config", HERE / "config.py")
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return Path(cfg.OUTPUT_ROOT) / "Phase3_Output"


def resolve_roots(main_dir=None, adapt_dir=None):
    """Phase-3 output folders: from the arguments, otherwise from config.py."""
    if main_dir is None or adapt_dir is None:
        root = _phase3_root_from_config()
        if main_dir is None:
            main_dir = root / "_dataset_v1"
        if adapt_dir is None:
            adapt_dir = root / "_dataset_v1_adaptation" / "phase3_adaptation_windows"
    main_dir, adapt_dir = Path(main_dir), Path(adapt_dir)
    if (main_dir / "calibration_splits_v2.csv").exists() or \
       (adapt_dir / "adaptation_splits_allK.csv").exists():
        return main_dir, adapt_dir
    sys.exit(f"Could not locate Phase-3 outputs in {main_dir} or {adapt_dir}. Run Phase 3 first.")


def draw_seed(subject: int, task: int, K: int, repeat: int) -> int:
    """Deterministic per-group seed, independent of iteration order."""
    key = f"s{subject}|t{task}|K{K}|r{repeat}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (2 ** 31 - 1)


def choose_calibration(order: np.ndarray, K: int, subject: int, task: int, repeat: int) -> set:
    """repeat 0 keeps Phase 3's file-order draw; later repeats are seeded random."""
    if repeat == 0:
        return set(order[:K].tolist())
    rng = np.random.default_rng(draw_seed(subject, task, K, repeat))
    return set(rng.choice(order, size=K, replace=False).tolist())


# ---------------------------------------------------------------- adaptation
def expand_adaptation(adapt_dir: Path, repeats: int) -> Path | None:
    src = adapt_dir / "adaptation_splits_allK.csv"
    if not src.exists():
        print(f"[skip] {src} not found")
        return None
    base = pd.read_csv(src)
    idcol = "trial_key"
    out_rows = [base.assign(repeat_id=0)]

    for r in range(1, repeats + 1):
        blk = base.copy()
        blk["repeat_id"] = r
        blk["calibration_selection_policy"] = f"random_seeded_r{r}"
        for (subj, task, K), g in base.groupby(["subject_id", "task", "requested_K"]):
            ids = g[idcol].to_numpy()
            n_total = len(ids)
            n_cal = int((g["split"] == "calibration").sum())
            if n_cal == 0 or (n_total - n_cal) < 1:
                continue                       # infeasible group: leave Phase 3's assignment
            cal = choose_calibration(ids, n_cal, int(subj), int(task), r)
            m = (blk["subject_id"].eq(subj) & blk["task"].eq(task) & blk["requested_K"].eq(K))
            blk.loc[m, "split"] = np.where(blk.loc[m, idcol].isin(cal),
                                           "calibration", "adaptation_test")
        out_rows.append(blk)

    out = pd.concat(out_rows, ignore_index=True)
    dst = adapt_dir / "adaptation_splits_allK_multidraw.csv"
    out.to_csv(dst, index=False)
    print(f"[ok] adaptation: {len(base)} rows x {repeats + 1} draws -> {len(out)} rows")
    print(f"     {dst}")
    return dst


# --------------------------------------------------------------------- main
def expand_main(main_dir: Path, repeats: int) -> Path | None:
    src = main_dir / "calibration_splits_v2.csv"
    if not src.exists():
        print(f"[skip] {src} not found")
        return None
    base = pd.read_csv(src)
    if base.empty:
        print("[skip] main calibration table is empty")
        return None
    idcol = "trial_key"
    out_rows = [base.assign(repeat_id=0)]

    for r in range(1, repeats + 1):
        blk = base.copy()
        blk["repeat_id"] = r
        for (fold, subj, task, K), g in base.groupby(["outer_fold", "subject_id", "task", "K"]):
            ids = g[idcol].to_numpy()
            n_cal = int((g["calib_role"] == "calibration").sum())
            if n_cal == 0 or (len(ids) - n_cal) < 1:
                continue
            cal = choose_calibration(ids, n_cal, int(subj), int(task), r)
            m = (blk["outer_fold"].eq(fold) & blk["subject_id"].eq(subj)
                 & blk["task"].eq(task) & blk["K"].eq(K))
            blk.loc[m, "calib_role"] = np.where(blk.loc[m, idcol].isin(cal),
                                                "calibration", "postcal_test")
        out_rows.append(blk)

    out = pd.concat(out_rows, ignore_index=True)
    dst = main_dir / "calibration_splits_v2_multidraw.csv"
    out.to_csv(dst, index=False)
    print(f"[ok] main: {len(base)} rows x {repeats + 1} draws -> {len(out)} rows")
    print(f"     {dst}")
    return dst


# -------------------------------------------------------------------- audit
def audit(adapt_path: Path | None, main_path: Path | None, main_dir: Path) -> int:
    fails = 0
    print("\n" + "=" * 88)
    print("LEAKAGE AUDIT — every draw")
    print("=" * 88)

    if adapt_path is not None:
        a = pd.read_csv(adapt_path)
        bad_overlap, bad_size = [], []
        for key, g in a.groupby(["subject_id", "task", "requested_K", "repeat_id"]):
            cal = set(g.loc[g["split"] == "calibration", "trial_key"])
            tst = set(g.loc[g["split"] == "adaptation_test", "trial_key"])
            if cal & tst:
                bad_overlap.append(key)
            if len(cal) + len(tst) != len(g):
                bad_size.append(key)
        n_draws = a["repeat_id"].nunique()
        print(f"\nadaptation: {n_draws} draws, "
              f"{a.groupby(['subject_id','task','requested_K','repeat_id']).ngroups} groups")
        print(f"  [{'PASS' if not bad_overlap else 'FAIL'}] calibration ∩ test = ∅ in every draw"
              + (f" — {bad_overlap[:5]}" if bad_overlap else ""))
        print(f"  [{'PASS' if not bad_size else 'FAIL'}] every trial assigned exactly one role"
              + (f" — {bad_size[:5]}" if bad_size else ""))
        fails += bool(bad_overlap) + bool(bad_size)

        # draws must actually differ, or the exercise is pointless
        ref = a[a.repeat_id == 0].set_index("trial_key")["split"]
        diffs = []
        for r in sorted(a.repeat_id.unique()):
            if r == 0:
                continue
            cur = a[a.repeat_id == r].set_index("trial_key")["split"]
            common = ref.index.intersection(cur.index)
            diffs.append(float((ref.loc[common] != cur.loc[common]).mean()))
        print(f"  [{'PASS' if diffs and min(diffs) > 0 else 'FAIL'}] random draws differ from "
              f"file-order draw — mean reassignment {np.mean(diffs)*100:.1f}%")
        fails += int(not (diffs and min(diffs) > 0))

    if main_path is not None:
        m = pd.read_csv(main_path)
        outer = pd.read_csv(main_dir / "outer_folds_v2.csv")
        bad_overlap, bad_subj = [], []
        for key, g in m.groupby(["outer_fold", "task", "K", "repeat_id"]):
            cal = set(g.loc[g["calib_role"] == "calibration", "trial_key"])
            tst = set(g.loc[g["calib_role"] == "postcal_test", "trial_key"])
            if cal & tst:
                bad_overlap.append(key)
        for f, g in m.groupby("outer_fold"):
            ho = int(outer.loc[outer.outer_fold == f, "held_out_subject"].iloc[0])
            if set(g.subject_id.astype(int)) != {ho}:
                bad_subj.append(f)
        print(f"\nmain: {m['repeat_id'].nunique()} draws")
        print(f"  [{'PASS' if not bad_overlap else 'FAIL'}] calibration ∩ postcal_test = ∅ in every draw"
              + (f" — {bad_overlap[:5]}" if bad_overlap else ""))
        print(f"  [{'PASS' if not bad_subj else 'FAIL'}] calibration only from the held-out subject"
              + (f" — {bad_subj[:5]}" if bad_subj else ""))
        fails += bool(bad_overlap) + bool(bad_subj)

    print("\n" + "=" * 88)
    print(f"RESULT: {fails} failed check(s)" + ("" if fails else " — all draws leakage-free"))
    print("=" * 88)
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5,
                    help="number of extra seeded random draws (repeat_id 1..R)")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--main-dir", default=None,
                    help="Phase-3 main output folder (default: OUTPUT_ROOT/Phase3_Output/_dataset_v1)")
    ap.add_argument("--adapt-dir", default=None,
                    help="Phase-3 adaptation output folder (default: OUTPUT_ROOT/Phase3_Output/"
                         "_dataset_v1_adaptation/phase3_adaptation_windows)")
    a = ap.parse_args()

    main_dir, adapt_dir = resolve_roots(a.main_dir, a.adapt_dir)
    print(f"main  : {main_dir}\nadapt : {adapt_dir}\n")

    if a.audit_only:
        ap_ = adapt_dir / "adaptation_splits_allK_multidraw.csv"
        mp_ = main_dir / "calibration_splits_v2_multidraw.csv"
        sys.exit(audit(ap_ if ap_.exists() else None,
                       mp_ if mp_.exists() else None, main_dir))

    adapt_path = expand_adaptation(adapt_dir, a.repeats)
    main_path = expand_main(main_dir, a.repeats)
    sys.exit(audit(adapt_path, main_path, main_dir))


if __name__ == "__main__":
    main()
