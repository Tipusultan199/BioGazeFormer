"""Clean-data detail columns of Table 7 for the clean-trained sensor-subset models.

v4_analysis.py reports macro-F1, rest-vs-movement balanced accuracy and per-class recall only for the comparison
models. This script computes the same columns, in the same way, for the seven clean-trained models (every non-empty
subset of EEG, EMG and eye tracking), and recomputes two rows already in the paper (BioGazeFormer and the
corruption-trained EMG+ET) as a check against T1_main_comparison.csv and T1c_per_class.csv.

    python v4_subset_details.py              # folders from config.py (run by reproduce_paper.py)

Writes <out>/tables/T1e_subset_models_clean.csv and prints it. Unit of analysis as in the paper: seeds are averaged
within each held-out participant, then participants are averaged. Reads only metrics.csv and the clean-data
predictions of each fit; trains nothing.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import v4_common as C
import v4_analysis as A

SUBSETS = ["EEG_Clean", "EMG_Clean", "ET_Clean", "EEG_EMG_Clean", "EEG_ET_Clean", "EMG_ET_Clean", "Concat3_Clean"]
CHECK = ["V4", "EMG_ET_CT"]                       # rows already in the paper; must reproduce T1 / T1c


def per_class_recall(R: "A.Results", model: str) -> pd.Series:
    """Clean-data recall per class (%), as in v4_analysis.c6c_per_class: seed mean within subject, then mean."""
    rows = []
    for _, ft in R.fits(model).iterrows():
        p = C.fit_dir(model, int(ft.fold_id), int(ft.seed), R.root) / "logits.npz"
        if not p.exists():
            continue
        with np.load(p) as z:                    # lazy: only the two arrays below are read
            if "main__S0__task" not in z.files:
                continue
            y = z["main__y_task"].astype(int)
            pred = z["main__S0__task"].argmax(1)
        for c in range(6):
            n = int((y == c).sum())
            if n:
                rows.append({"subject": int(ft.subject), "class": A.CLASS_NAMES[c],
                             "recall": 100.0 * int(((pred == c) & (y == c)).sum()) / n})
    if not rows:
        return pd.Series(dtype=float)
    P = pd.DataFrame(rows).groupby(["class", "subject"]).recall.mean().reset_index()
    return P.groupby("class").recall.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.OUT_ROOT))
    ap.add_argument("--out", default=str(C.RESULTS_ROOT), help="analysis folder that holds tables/")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    R = A.Results(root)
    rows = []
    for m in SUBSETS + CHECK:
        if not R.has(m):
            print("MISSING model:", m)
            continue
        r = {"model": m, "label": A.LABEL.get(m, m),
             "n_subjects": int(R.subj(m, "task6_balanced_accuracy").size), "n_fits": int((R.m.model == m).sum()),
             "clean_bacc": 100 * R.subj(m, "task6_balanced_accuracy").mean(),
             "clean_f1": 100 * R.subj(m, "task6_macro_f1").mean(),
             "action_bacc": 100 * R.subj(m, "action_balanced_accuracy").mean()}
        rec = per_class_recall(R, m)
        for c in A.CLASS_NAMES:
            r[f"recall_{c}"] = float(rec.get(c, np.nan))
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(out / "tables" / "T1e_subset_models_clean.csv", index=False)

    show = T.drop(columns=["model"]).copy()
    show.columns = [c.replace("recall_", "") for c in show.columns]
    pd.set_option("display.width", 200)
    print("\nClean data, held-out participants (%):")
    print(show.round(1).to_string(index=False))

    # the two rows already in the paper must match the main analysis exactly
    t1, t1c = out / "tables" / "T1_main_comparison.csv", out / "tables" / "T1c_per_class.csv"
    if t1.exists():
        old = pd.read_csv(t1).set_index("model")
        new = T.set_index("model")
        for m in CHECK:
            if m in old.index and m in new.index:
                d = max(abs(old.loc[m, k] - new.loc[m, k]) for k in ("clean_bacc", "clean_f1", "action_bacc"))
                print(f"check {m} vs T1: max |difference| = {d:.6f}")
    if t1c.exists():
        old = pd.read_csv(t1c)
        old = old[old.scenario == "S0"]
        for m in CHECK:
            o = old[old.model == m].set_index("class").recall
            n = T.set_index("model").loc[m, [f"recall_{c}" for c in o.index]] if m in set(T.model) else None
            if n is not None and len(o):
                print(f"check {m} vs T1c: max |difference| = {np.max(np.abs(o.values - n.values)):.6f}")
    print("wrote", out / "tables" / "T1e_subset_models_clean.csv")


if __name__ == "__main__":
    main()
