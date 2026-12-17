"""Write the rows of the model tables of the paper (LaTeX) from the analysis tables.

    python make_paper_tables.py                       # folders from config.py
    python make_paper_tables.py --results <folder>    # folder that holds tables/ (written by v4_analysis.py)

Reads <results>/tables/*.csv (v4_analysis.py, v4_subset_details.py) and the CPU timing table
<fits>/_latency/latency_cpu_labpc.csv, and writes <results>/paper_tables/:
    tab_main.tex, tab_stats.tex, tab_details.tex, tab_unseen.tex, tab_reliability.tex,
    tab_secondary.tex, tab_ablations.tex, tab_cost.tex
        the body of each table: the rows between \\midrule and \\bottomrule, in the order of the paper
    table_notes.txt
        numbers quoted in the table notes (models ranked, comparisons per Holm family, Nemenyi CD)
Nothing is computed here; every value is read from the analysis tables and only rounded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import v4_common as C

# Row order of the comparison tables and the names used in the paper.
ORDER = ["V4", "EMG_ET_CT", "GatedFusion_CT", "MeanFusion_CT", "LateFusion_CT", "TMC_CT", "EarlyFusion_CT"]
NAME = {"V4": "BioGazeFormer", "EMG_ET_CT": "EMG+ET", "GatedFusion_CT": "Gated fusion", "MeanFusion_CT": "Mean fusion",
        "LateFusion_CT": "Late fusion", "TMC_CT": "TMC", "EarlyFusion_CT": "Early fusion",
        "Concat3_Clean": "Clean-trained reference", "RAW_LR": "Raw-feature reliability", "CONF": "Confidence only"}
REL_SYSTEMS = ["V4", "TMC_CT", "RAW_LR", "CONF"]           # rows of the reliability table
ABLATION_ROWS = [("V4", "Full model"), ("V4_E2E", "End-to-end reliability (no integrity target)"),
                 ("V4_HingeRel", "Ranking-loss reliability"), ("V4_NoDiscount", "No discounting (availability only)"),
                 ("V4_StdPool", "Old damage pool (14 standard conditions)"), ("V4_NoCtx", "No cross-sensor context"),
                 ("V4_JointOnly", "Joint source only"), ("V4_NoTrans", "No transition training")]
SUBSET_ROWS = [("Concat3_Clean", "All three sensors", None), ("EMG_ET_Clean", "EMG and ET", "S1"),
               ("EEG_ET_Clean", "EEG and ET", "S2"), ("EEG_EMG_Clean", "EEG and EMG", "S3"),
               ("EEG_Clean", "EEG only", "S4"), ("EMG_Clean", "EMG only", "S5"), ("ET_Clean", "ET only", "S6")]
REMOVALS = ["S1", "S2", "S3", "S4", "S5", "S6"]           # EEG / EMG / ET removed; only EEG / EMG / ET left
WORST = {"ET_CHLOSS75": "ET, 75\\% of channels lost", "EMG_ATTEN10": "EMG at 10\\% amplitude",
         "ET_GAZEOFF3": "gaze offset, 3 SD", "EMG_OFFSKIN": "EMG off the skin"}
CPU_THREADS = 4                                           # the CPU setting reported in the paper
STRIDE_MS = 248.0
DAG, DDAG = r"$^\dagger$", r"$^\ddagger$"


def num(x, d: int = 1) -> str:
    """Rounded number; a negative value is set in math mode, a value that rounds to zero loses its sign."""
    s = f"{x:.{d}f}"
    if s.startswith("-") and float(s) != 0:
        return f"${s}$"
    return s.lstrip("-")


def pval(p: float) -> str:
    s = r"$<$0.001" if p < 0.001 else f"{p:.3f}"
    return r"\textbf{" + s + "}" if p < 0.05 else s


def row(cells) -> str:
    return " & ".join(cells) + r" \\"


class Tables:
    def __init__(self, results: Path):
        self.dir = Path(results) / "tables"

    def load(self, name: str, **kw) -> pd.DataFrame:
        return pd.read_csv(self.dir / f"{name}.csv", **kw)

    def has(self, name: str) -> bool:
        return (self.dir / f"{name}.csv").exists()


def present(models, index) -> list:
    return [m for m in models if m in index]


def tab_main(T: Tables) -> list:
    T1 = T.load("T1_main_comparison").set_index("model")
    out = []

    def acc(r, key, m):
        hi = m != "V4" and r[f"{key}_p_holm"] < 0.05 and r[f"{key}_delta"] > 0
        return num(r[key]) + (DAG if hi else "")

    for m in present(ORDER, T1.index) + (["Concat3_Clean"] if "Concat3_Clean" in T1.index else []):
        if m == "Concat3_Clean":
            out.append(r"\addlinespace")
        r = T1.loc[m]
        worst = WORST.get(r.worst_condition)
        if worst is None:
            print(f"[warn] no paper label for worst condition {r.worst_condition} ({m}); add it to WORST")
            worst = str(r.worst_condition)
        out.append(row([NAME[m], num(r.params / 1e6, 2), acc(r, "clean_bacc", m), acc(r, "MR_std", m),
                        acc(r, "MR_real", m), acc(r, "MR_heldout", m), f"{num(r.worst_condition_bacc)} ({worst})",
                        num(r.cvar20_MR_std)]))
    return out


def tab_stats(T: Tables) -> list:
    T1 = T.load("T1_main_comparison").set_index("model")
    out = []
    models = present(ORDER, T1.index)
    for m in models + (["Concat3_Clean"] if "Concat3_Clean" in T1.index else []):
        if m == "Concat3_Clean":
            out.append(r"\addlinespace")
        r = T1.loc[m]
        cells = [NAME[m]]
        for k in ("clean_bacc", "MR_std", "MR_real", "MR_heldout"):
            cells += (["--"] * 3 if m == "V4" else
                      [num(r[f"{k}_delta"], 2), num(r[f"{k}_dz"], 2), pval(r[f"{k}_p_holm"])])
        cells += ["--" if pd.isna(r[k]) else num(r[k], 2) for k in ("rank_clean", "rank_MR_std")]
        out.append(row(cells))
    return out


def tab_details(T: Tables) -> list:
    T1 = T.load("T1_main_comparison").set_index("model")
    pc = T.load("T1c_per_class")
    pc = pc[pc.scenario == "S0"].pivot_table(index="model", columns="class", values="recall")
    T5 = T.load("T5_fallback").set_index("model")
    T5b = T.load("T5b_learned_dependence")
    sig = {(r.model, r.scenario): ("$^{-}$" if r.penalty > 0 else "$^{+}$") for r in T5b.itertuples() if r.p_holm < 0.05}
    classes = [C.TASK_NAMES[k] for k in range(6)]
    out = []
    for m in present(ORDER, T1.index):
        r = T1.loc[m]
        f1 = num(r.clean_f1) + (DAG if m != "V4" and r.clean_f1_p_holm < 0.05 and r.clean_f1_delta > 0 else "")
        rm = num(r.action_bacc) + (DAG if m != "V4" and r.action_bacc_p_holm < 0.05 and r.action_bacc_delta > 0 else "")
        cells = [NAME[m], f1, rm] + [num(pc.loc[m, c]) for c in classes]
        cells += [num(T5.loc[m, s]) + sig.get((m, s), "") for s in REMOVALS]
        out.append(row(cells))
    if T.has("T1e_subset_models_clean"):
        S = T.load("T1e_subset_models_clean").set_index("model")
        out.append(r"\addlinespace")
        out.append(r"\multicolumn{15}{@{}l}{\textit{Trained on clean data with all three sensors or a subset of them}} \\")
        for m, label, col in SUBSET_ROWS:
            if m not in S.index:
                continue
            r = S.loc[m]
            cells = [label, num(r.clean_f1), num(r.action_bacc)] + [num(r[f"recall_{c}"]) for c in classes]
            if col is None:                       # the all-sensor model: accuracy after each removal at test time
                cells += [num(T5.loc[m, s]) + sig.get((m, s), "") for s in REMOVALS]
            else:                                 # a subset model: its clean accuracy under its missing sensors
                cells += [num(r.clean_bacc) if s == col else "--" for s in REMOVALS]
            out.append(row(cells))
    else:
        print("[info] T1e_subset_models_clean.csv not found: run v4_subset_details.py for the lower block of tab_details")
    return out


def tab_unseen(T: Tables) -> list:
    U = T.load("T6b_external_pooled").set_index("model")
    others = sorted(present([m for m in ORDER if m != "V4"], U.index), key=lambda m: -U.loc[m, "acc_mean"])
    out = []
    for m in (["V4"] if "V4" in U.index else []) + others:
        r = U.loc[m]
        wins = "--" if m == "V4" else f"{int(r.v4_minus_model_wins)}/{int(r.v4_minus_model_n)}"
        out.append(row([NAME[m], num(r.acc_mean), num(r.acc_mean_earlier), num(r["acc_mean_post-freeze"]), wins]))
    return out


def tab_reliability(T: Tables) -> list:
    S = T.load("T3b_reliability_summary").set_index("system")
    E = T.load("T3e_real_et_loss").set_index("system")
    P = T.load("T4_separation").set_index("system")
    Dfr = T.load("T4e_deferral_reasons").set_index("system")

    def g(df, s, col, d=2, scale=1.0):
        return num(df.loc[s, col] * scale, d) if s in df.index and col in df and pd.notna(df.loc[s, col]) else "--"

    out = []
    for s in REL_SYSTEMS:
        if s not in P.index and s not in S.index:
            continue
        # Raw-feature reliability has a sensor flag only; its intent column in T4 is borrowed, so it is not shown.
        intent = "--" if s == "RAW_LR" else g(P, s, "intent_auc_transition_vs_clean")
        out.append(row([NAME[s], g(S, s, "auroc_std"), g(S, s, "auroc_real"), g(S, s, "auroc_heldout"),
                        g(S, s, "loc_acc_damaging_real", 1, 100.0), g(E, s, "spearman_mean"),
                        g(P, s, "cause_auc_seen"), g(P, s, "cause_auc_heldout"),
                        g(P, s, "sensor_auc_transition_vs_clean"), intent,
                        g(Dfr, s, "reason_bacc", 1, 100.0)]))
    return out


def tab_secondary(T: Tables) -> list:
    T7 = T.load("T7_calibration").set_index("model")
    T8 = T.load("T8d_temporal_all_models").set_index("model")
    T13 = T.load("T13_real_lowET").set_index("model")
    tests = pd.concat([T.load("T7b_calibration_tests"), T.load("T13b_real_lowET_tests"), T.load("T8e_temporal_tests")])
    tests = tests.drop_duplicates(["metric", "comparator"]).set_index(["metric", "comparator"]).sort_index()

    def mark(metric, m, lower_is_better=True):
        """dagger: BioGazeFormer better, double dagger: comparison model better (delta = V4 - model)."""
        if m == "V4" or (metric, m) not in tests.index:
            return ""
        t = tests.loc[(metric, m)]
        if t.p_holm >= 0.05:
            return ""
        v4_better = (t.delta < 0) if lower_is_better else (t.delta > 0)
        return DAG if v4_better else DDAG

    out = []
    for m in present(ORDER, T7.index):
        c = T7.loc[m]
        out.append(row([NAME[m],
                        num(c.ece_S0) + mark("ece_S0", m),
                        num(c.brier_S0, 3),
                        num(c.aurc_S0, 3) + mark("aurc_S0", m),
                        num(c.ece_ET_INVALID75) + mark("ece_ET_INVALID75", m),
                        num(c.ece_EMG_ATTEN25),
                        num(T13.loc[m, "false_action_lowET"]) + mark("false_action_lowET", m),
                        num(100 * T8.loc[m, "false_action_rate_before_onset"]) + mark("false_action_rate_before_onset", m),
                        num(T8.loc[m, "onset_detection_delay_s"], 2) + mark("onset_detection_delay_s", m),
                        num(100 * T8.loc[m, "flip_rate_S0"]) + mark("flip_rate_S0", m)]))
    return out


def tab_ablations(T: Tables) -> list:
    A = T.load("T2_ablations").set_index("model")
    B = T.load("T2b_ablation_tests").set_index(["model", "metric"])
    cols = [("clean", 1), ("MR_real", 1), ("rel_auroc_seen", 2), ("rel_auroc_heldout", 2), ("cause_auroc", 2),
            ("intent_auroc", 2)]
    out = []
    for m, label in ABLATION_ROWS:
        if m not in A.index:
            continue
        cells = [label]
        for k, d in cols:
            mk = ""
            if m != "V4" and (m, k) in B.index and B.loc[(m, k), "p_holm"] < 0.05:
                mk = DAG if B.loc[(m, k), "delta"] < 0 else DDAG          # delta = variant - full model
            cells.append(num(A.loc[m, k], d) + mk)
        out.append(row(cells))
    return out


def tab_cost(T: Tables, cpu_csv: Path) -> list:
    T9 = T.load("T9_latency").set_index("model")
    if not Path(cpu_csv).exists():
        print(f"[info] no CPU timing table at {cpu_csv}; tab_cost skipped")
        return []
    cpu = pd.read_csv(cpu_csv)
    cpu = cpu[cpu.threads == CPU_THREADS].set_index("model")
    out = []
    for m in present(ORDER, T9.index):
        g = T9.loc[m]
        c = cpu.loc[m] if m in cpu.index else None
        out.append(row([NAME[m], num(g.params / 1e6, 2), num(g.gflops_per_window, 2),
                        num(g.gpu_ms_per_window_b1, 1), num(g.gpu_ms_per_window_b32, 2),
                        num(c.b1_ms, 1) if c is not None else "--", num(c.b32_ms, 1) if c is not None else "--",
                        str(int(STRIDE_MS // c.b1_ms)) if c is not None else "--",
                        num(g.train_seconds_median / 60, 1)]))
    return out


def table_notes(T: Tables) -> list:
    T1 = T.load("T1_main_comparison").set_index("model")
    ranked = T1.rank_clean.notna().sum()
    holm = int(T1.drop(index="V4", errors="ignore").clean_bacc_p_holm.notna().sum())
    lines = [f"tab_main / tab_stats: {ranked} models in the Friedman ranks (ranks range from 1 to {ranked}); "
             f"Holm correction over {holm} comparisons per column"]
    rs = T.dir / "T1_rank_stats.json"
    if rs.exists():
        j = json.loads(rs.read_text())
        lines.append(f"Nemenyi critical difference {j.get('rank_clean_cd', float('nan')):.2f}; Friedman p clean "
                     f"{j.get('rank_clean_friedman_p', float('nan')):.2g}, standard {j.get('rank_MR_std_friedman_p', float('nan')):.2g}")
    if T.has("T6b_external_pooled"):
        U = T.load("T6b_external_pooled")
        lines.append(f"tab_unseen: {len(U) - 1} comparison models; Holm correction over {len(U) - 1} comparisons")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(C.RESULTS_ROOT), help="folder that holds tables/ (default: config.py)")
    ap.add_argument("--cpu", default=str(C.OUT_ROOT / "_latency" / "latency_cpu_labpc.csv"),
                    help="CPU timing table of the paper (v4_latency.py --device cpu --threads 1,2,4,8,12 --runs 3)")
    args = ap.parse_args()
    T = Tables(Path(args.results))
    if not T.has("T1_main_comparison"):
        sys.exit(f"no analysis tables under {T.dir}; run v4_analysis.py first")
    out = Path(args.results) / "paper_tables"
    out.mkdir(parents=True, exist_ok=True)
    built = {"tab_main": tab_main(T), "tab_stats": tab_stats(T), "tab_details": tab_details(T),
             "tab_unseen": tab_unseen(T) if T.has("T6b_external_pooled") else [],
             "tab_reliability": tab_reliability(T), "tab_secondary": tab_secondary(T),
             "tab_ablations": tab_ablations(T), "tab_cost": tab_cost(T, Path(args.cpu))}
    for name, rows in built.items():
        if rows:
            (out / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    (out / "table_notes.txt").write_text("\n".join(table_notes(T)) + "\n", encoding="utf-8", newline="\n")
    print("wrote", ", ".join(f"{k} ({len(v)} rows)" for k, v in built.items() if v), "->", out)


if __name__ == "__main__":
    main()
