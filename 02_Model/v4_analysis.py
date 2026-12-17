"""
STEP 7 — analysis: every claim -> statistics, tables, figures, pre-declared verdicts.

    python v4_analysis.py                      # fits and results folders from config.py
    python reproduce_paper.py                  # this analysis + subset details + LaTeX rows (one command)

Outputs (all CSV tables have a matching figure where one helps):
    paper_numbers.md                    every headline number, by research question, with its source table
    verdicts_v4.txt / verdicts_v4.csv   SC1-SC11, PASS / FAIL / NOT EVALUATED
    integrity.txt, analysis_errors.txt  must read "ALL INTEGRITY CHECKS PASS" / "no section failed"
    tables/T0_dataset.csv               windows per subject and class, transition / real low-ET windows
    tables/T1_*                         C6  accuracy + robustness vs fair baselines (CI, dz, Holm, ranks, CVaR);
                                        T1b every condition; T1c per class
    tables/T2_ablations.csv, T2b        every V4 ablation on accuracy, reliability, separation, intent tracking
    tables/T3_* (T3-T3e)                C2/C3 reliability: AUROC/AUPRC, localization, undamaged sensors,
                                        equivalence on transitions, real ET loss, paired tests
    tables/T4_* (T4-T4e)                C4/C1 2x2 separation, tests, readout selectivity, deferral reasons
    tables/T5_fallback.csv, T5b         C5  sensor loss + learned dependence (all 6 loss patterns)
    tables/T6_external_subjects.csv     unseen participants Sub-1/10/11/12/15 + post-freeze Sub-34/35/37; T6b pooled
    tables/T7_* (T7-T7c)                C8  ECE / NLL / Brier / AURC, tests, risk-coverage curves
    tables/T8_* (T8-T8e)                C7  evolving intent (V4) + tracking / onset / stability for every model
    tables/T9_latency.csv               C9  parameters, ms per window, training time
    tables/T10_* (T10-T10c)             C10 transfer learning, external subjects, capacity ladder
    tables/T11, T12, T13, T14, T15      new-subject outputs, Shapley contribution, real ET loss, negative
                                        control, seed variance
    figures/F3-F14, F6b/F6c, F9b, S1    *.pdf + *.png

The held-out subject is the unit of analysis: seeds are averaged within subject
before any test. Paired tests are two-sided Wilcoxon signed-rank with Holm
correction inside each declared family. Everything is computed from the saved
per-fit artifacts, so the script can be re-run at any time.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import minimize_scalar

import v4_common as C
import v4_degrade as D

warnings.filterwarnings("ignore", category=RuntimeWarning)

PRIMARY = ["V4", "TMC_CT", "MeanFusion_CT", "LateFusion_CT", "GatedFusion_CT", "EarlyFusion_CT", "EMG_ET_CT"]
CT_BASELINES = ["MeanFusion_CT", "LateFusion_CT", "GatedFusion_CT", "EarlyFusion_CT", "EMG_ET_CT"]
ABLATIONS = ["V4_HingeRel", "V4_E2E", "V4_NoDiscount", "V4_StdPool", "V4_NoCtx", "V4_JointOnly", "V4_NoTrans"]
REL_MODELS = ["V4"] + ABLATIONS
# SC3 was defined before the main run against two comparators: raw-feature reliability and our earlier model.
# The earlier model is not part of this code or of the paper; its held-out-family detection AUROC from the full
# analysis of 2026-10-09 is kept here so that SC3 is evaluated exactly as it was defined.
SC3_EARLIER_MODEL_AUROC = 0.697262
# Clean-trained concat references: one per non-empty sensor subset (exact Shapley values, learned dependence)
COALITION_MODEL = {("EEG", "EMG", "ET"): "Concat3_Clean", ("EEG", "EMG"): "EEG_EMG_Clean", ("EEG", "ET"): "EEG_ET_Clean",
                   ("EMG", "ET"): "EMG_ET_Clean", ("EEG",): "EEG_Clean", ("EMG",): "EMG_Clean", ("ET",): "ET_Clean"}
# Removal scenario -> sensors that remain
REMOVAL_KEEP = {"S0": ("EEG", "EMG", "ET"), "S1": ("EMG", "ET"), "S2": ("EEG", "ET"), "S3": ("EEG", "EMG"),
                "S4": ("EEG",), "S5": ("EMG",), "S6": ("ET",)}
REMOVAL_NAME = {"S1": "EEG lost", "S2": "EMG lost", "S3": "Eye tracking lost", "S4": "EMG + ET lost",
                "S5": "EEG + ET lost", "S6": "EEG + EMG lost"}
CHANCE6 = 1.0 / 6.0
CLASS_NAMES = [C.TASK_NAMES[k] for k in range(6)]
LABEL = {"V4": "BioGazeFormer", "TMC_CT": "TMC", "MeanFusion_CT": "Mean fusion",
         "LateFusion_CT": "Late fusion", "GatedFusion_CT": "Gated fusion", "EarlyFusion_CT": "Early fusion",
         "EMG_ET_CT": "EMG+ET", "RAW_LR": "Raw-feature reliability", "CONF": "Confidence only",
         "V4_HingeRel": "ranking-loss reliability", "V4_E2E": "end-to-end reliability (no target)",
         "V4_NoDiscount": "no discounting", "V4_StdPool": "old corruption pool", "V4_NoCtx": "no cross-sensor context",
         "V4_JointOnly": "joint source only", "V4_NoTrans": "no transition training",
         "Concat3_Clean": "Concat, clean-trained", "EEG_Clean": "EEG only", "EMG_Clean": "EMG only", "ET_Clean": "ET only",
         "EEG_EMG_Clean": "EEG+EMG", "EEG_ET_Clean": "EEG+ET", "EMG_ET_Clean": "EMG+ET (clean)"}
# Validated categorical slots (dataviz palette, light mode, white surface): blue, orange, aqua, yellow, magenta.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
MODEL_COLOR = {"V4": SLOT[0], "TMC_CT": SLOT[2], "RAW_LR": SLOT[3], "CONF": SLOT[4]}
BEST_CT_COLOR = SLOT[3]          # "best corruption-trained baseline" (never shown together with RAW_LR)
MOD_COLOR = {"EEG": SLOT[0], "EMG": SLOT[1], "ET": SLOT[2]}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#e34948", "#f0efec", "#2a78d6"]     # red <-> gray midpoint <-> blue (palette diverging pair)
# per-subject frames shared between sections (e.g. the ablation table reuses the 2x2 results)
PER_SUBJECT: Dict[str, pd.DataFrame] = {}
# models left out of this analysis run (--exclude-models); recorded in <out>/excluded_models.txt
EXCLUDE: set = set()


# the models of this study; a results folder may also hold fits of other, earlier models, which are ignored
STUDY_MODELS = set(PRIMARY + ABLATIONS + list(COALITION_MODEL.values()))


def keep(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Rows of the study's models only (minus any --exclude-models) from a table that carries a `model` column."""
    if df is None or "model" not in df:
        return df
    return df[df.model.isin(STUDY_MODELS) & ~df.model.isin(EXCLUDE)].reset_index(drop=True)


# ============================================================================
# Small statistics helpers
# ============================================================================
def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC that `pos` scores exceed `neg` scores (Mann-Whitney), NaN if empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = sps.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(x, y, min_n: int = 5) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(sps.spearmanr(x[ok], y[ok]).correlation)


def paired(a: pd.Series, b: pd.Series, n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    common = a.dropna().index.intersection(b.dropna().index)
    if len(common) < 3:
        return {"n": len(common), "delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "dz": np.nan,
                "wins": np.nan, "losses": np.nan, "p": np.nan}
    d = a.loc[common].to_numpy(float) - b.loc[common].to_numpy(float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    try:
        p = float(sps.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    sd = d.std(ddof=1)
    return {"n": len(d), "delta": float(d.mean()), "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)), "dz": float(d.mean() / sd) if sd > 0 else np.nan,
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "p": p}


def one_sample(x: pd.Series, n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Mean of per-subject values with bootstrap 95 % CI, Wilcoxon vs 0 and dz."""
    return paired(x, pd.Series(0.0, index=x.index), n_boot, seed)


def boot_ci(x, level: float = 0.95, n_boot: int = 10000, seed: int = 0) -> Tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    b = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(1)
    a = (1 - level) / 2 * 100
    return float(np.percentile(b, a)), float(np.percentile(b, 100 - a))


def auprc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Average precision for `pos` (positive class) vs `neg`; higher score = more positive."""
    from sklearn.metrics import average_precision_score
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(average_precision_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def holm_by(T: pd.DataFrame, p_col: str, by: Sequence[str]) -> pd.Series:
    """Holm correction of `p_col` inside each group of `by` (one declared family per group)."""
    out = pd.Series(np.nan, index=T.index)
    for _, g in T.groupby(list(by)):
        out.loc[g.index] = C.holm(g[p_col].tolist())
    return out


def risk_coverage(p: np.ndarray, y: np.ndarray, grid: np.ndarray) -> Tuple[np.ndarray, float]:
    """Selective risk at each coverage in `grid` and the area under the risk-coverage curve (AURC)."""
    order = np.argsort(-p.max(1), kind="stable")
    err = (p.argmax(1)[order] != y[order]).astype(float)
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    k = np.clip(np.ceil(grid * len(err)).astype(int) - 1, 0, len(err) - 1)
    return cum[k], float(cum.mean())


def brier(p: np.ndarray, t: np.ndarray) -> float:
    """Multiclass Brier score; t is one-hot or a soft (mixture) target."""
    return float(np.mean(np.sum((p - t) ** 2, axis=1)))


def shapley3(v: Dict[frozenset, float], players: Sequence[str] = C.MODALITIES) -> Dict[str, float]:
    """Exact Shapley values of a 3-player game given v for every subset (v[frozenset()] = chance)."""
    from itertools import combinations
    n = len(players)
    phi = {}
    for pl in players:
        others = [q for q in players if q != pl]
        tot = 0.0
        for k in range(len(others) + 1):
            for S in combinations(others, k):
                S = frozenset(S)
                w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                tot += w * (v[S | {pl}] - v[S])
        phi[pl] = tot
    return phi


def softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(p, y, n_bins=15):
    return C.expected_calibration_error(p, y, n_bins)


def coverage_at_risk(p: np.ndarray, y: np.ndarray, risk: float = 0.05) -> float:
    conf = p.max(1)
    order = np.argsort(-conf, kind="stable")
    err = (p.argmax(1)[order] != y[order]).astype(float)
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    ok = np.where(cum <= risk)[0]
    return float((ok.max() + 1) / len(err)) if len(ok) else 0.0


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    q05 = {2: 1.960, 3: 2.344, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
           12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544}
    return q05.get(k, np.nan) * math.sqrt(k * (k + 1) / (6.0 * n))


# ============================================================================
# Loading
# ============================================================================
class Results:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.m = keep(C.collect_metrics(self.root))
        if self.m.empty:
            raise SystemExit(f"no finished fits under {self.root}")
        self.m["subject"] = self.m["test_subject_id"].astype(int)
        self.models = sorted(self.m.model.unique())
        self._cache: Dict[Tuple[str, int, int, str], dict] = {}
        self.extra_manifest = self._read_csv(C.EXTRA_ROOT / "extra_window_manifest.csv")
        self.trial_timing = self._read_csv(C.EXTRA_ROOT / "trial_timing.csv")
        self.main_manifest = self._read_csv(C.WINDOW_MANIFEST, usecols=["window_id", "trial_key", "trial_task",
                                                                       "start_s", "end_s", "start_idx", "cov_et"])

    @staticmethod
    def _read_csv(p: Path, **kw) -> Optional[pd.DataFrame]:
        try:
            return pd.read_csv(p, **kw) if Path(p).exists() else None
        except Exception:
            return None

    def has(self, model: str) -> bool:
        return model in self.models

    def fits(self, model: str) -> pd.DataFrame:
        return self.m[self.m.model == model][["model", "fold_id", "seed", "subject"]]

    def subj(self, model: str, col: str) -> pd.Series:
        """Per-subject (seed-averaged) value of a metrics column."""
        g = self.m[self.m.model == model]
        if g.empty or col not in g:
            return pd.Series(dtype=float)
        return g.groupby("subject")[col].mean()

    def npz(self, model: str, fold: int, seed: int, kind: str) -> Optional[dict]:
        key = (model, fold, seed, kind)
        if key not in self._cache:
            p = C.fit_dir(model, fold, seed, self.root) / f"{kind}.npz"
            if not p.exists():
                return None
            with np.load(p) as z:
                self._cache[key] = {k: z[k] for k in z.files}
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def quality(self, fold: int) -> Optional[dict]:
        if not hasattr(self, "_qcache"):
            self._qcache: Dict[int, Optional[dict]] = {}
        fold = int(fold)
        if fold not in self._qcache:
            p = self.root / "_fold_quality" / f"fold_{fold:03d}.npz"
            if not p.exists():
                self._qcache[fold] = None
            else:
                with np.load(p) as z:
                    self._qcache[fold] = {k: z[k] for k in z.files}
        return self._qcache[fold]

    def best_ct(self) -> Optional[str]:
        """Corruption-trained baseline with the highest mean robust accuracy (17 standard conditions)."""
        add_summaries(self)
        cts = [m for m in CT_BASELINES if self.has(m)]
        return max(cts, key=lambda m: self.subj(m, "MR_std").mean()) if cts else None


def scen_cols(scenarios: Iterable[str], metric: str = "task6_balanced_accuracy") -> List[str]:
    return [metric if s == "S0" else f"main_{s}_{metric}" for s in scenarios]


# ============================================================================
# Figure style
# ============================================================================
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "lines.linewidth": 1.5, "lines.markersize": 4,
    })
    return plt


def save_fig(fig, out: Path, name: str):
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / "figures" / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)


# ============================================================================
# C6 — accuracy and robustness vs fair baselines
# ============================================================================
def add_summaries(R: Results) -> None:
    if "MR_std" in R.m:
        return
    for name, sc in (("MR_std", D.ROBUST_STD), ("MR_real", D.ROBUST_REAL), ("MR_heldout", D.ROBUST_HELDOUT)):
        cols = [c for c in scen_cols(sc) if c in R.m]
        R.m[name] = R.m[cols].mean(axis=1) if cols else np.nan


def c6_main(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    add_summaries(R)
    models = [m for m in PRIMARY + ["Concat3_Clean"] if R.has(m)]
    metrics = {"clean_bacc": "task6_balanced_accuracy", "clean_f1": "task6_macro_f1",
               "adl_bacc": "adl_balanced_accuracy", "action_bacc": "action_balanced_accuracy",
               "MR_std": "MR_std", "MR_real": "MR_real",
               "MR_heldout": "MR_heldout", "inv75": "main_ET_INVALID75_task6_balanced_accuracy",
               "S3": "main_S3_task6_balanced_accuracy", "offskin": "main_EMG_OFFSKIN_task6_balanced_accuracy"}
    metrics = {k: c for k, c in metrics.items() if c in R.m}
    deg_conds = [s for s in D.EVAL_MAIN if D.SPECS[s]["split"] in ("std", "real", "heldout")]
    rows = []
    for mdl in models:
        r = {"model": mdl, "label": LABEL.get(mdl, mdl), "n_subjects": R.subj(mdl, "task6_balanced_accuracy").size,
             "n_fits": int((R.m.model == mdl).sum()), "params": int(R.m[R.m.model == mdl].n_params.iloc[0])}
        for k, col in metrics.items():
            s = R.subj(mdl, col) * 100
            r[k], r[k + "_sd"] = s.mean(), s.std(ddof=1)
            r[k + "_ci_lo"], r[k + "_ci_hi"] = boot_ci(s)
        # robustness beyond the mean: worst condition, worst 20 % of subjects (CVaR), drop from clean
        cond = {s: (R.subj(mdl, c) * 100).mean() for s, c in zip(deg_conds, scen_cols(deg_conds)) if c in R.m}
        if cond:
            worst = min(cond, key=cond.get)
            r["worst_condition"], r["worst_condition_bacc"] = worst, cond[worst]
        for k in ("clean_bacc", "MR_std"):
            s = (R.subj(mdl, metrics.get(k, "")) * 100).sort_values() if k in metrics else pd.Series(dtype=float)
            if len(s):
                r[f"cvar20_{k}"] = s.iloc[: max(1, int(math.ceil(0.2 * len(s))))].mean()
        if "MR_std" in r and "clean_bacc" in r:
            r["drop_clean_to_MR_std"] = r["clean_bacc"] - r["MR_std"]
        rows.append(r)
    T = pd.DataFrame(rows)
    if R.has("V4"):
        for k, col in metrics.items():
            ps = []
            for mdl in models:
                if mdl == "V4":
                    ps.append(np.nan)
                    continue
                pr = paired(R.subj("V4", col) * 100, R.subj(mdl, col) * 100)
                for f_ in ("delta", "ci_lo", "ci_hi", "dz", "wins", "losses", "p"):
                    T.loc[T.model == mdl, f"{k}_{f_}"] = pr[f_]
                ps.append(pr["p"])
            T[f"{k}_p_holm"] = C.holm(ps)
    # Friedman average ranks on the primary systems (clean BAcc and MR_std)
    for key, col in (("rank_clean", "task6_balanced_accuracy"), ("rank_MR_std", "MR_std")):
        mat = pd.DataFrame({m: R.subj(m, col) for m in PRIMARY if R.has(m)}).dropna()
        if mat.shape[0] >= 3 and mat.shape[1] >= 3:
            ranks = mat.rank(axis=1, ascending=False).mean()
            for m, v in ranks.items():
                T.loc[T.model == m, key] = v
            T.attrs[key + "_cd"] = nemenyi_cd(mat.shape[1], mat.shape[0])
            T.attrs[key + "_friedman_p"] = float(sps.friedmanchisquare(*[mat[c] for c in mat]).pvalue)
    T = T.sort_values("MR_std", ascending=False)
    T.to_csv(out / "tables" / "T1_main_comparison.csv", index=False)
    # every held-out subject (supplementary): clean and mean-robust BAcc per model
    pd.concat({k: pd.DataFrame({m: R.subj(m, c) * 100 for m in models}) for k, c in
               (("clean_bacc", "task6_balanced_accuracy"), ("MR_std", "MR_std"))}, axis=1).round(2).to_csv(
        out / "tables" / "T1d_per_subject.csv")
    json.dump({k: v for k, v in T.attrs.items()}, open(out / "tables" / "T1_rank_stats.json", "w"), indent=2)

    # SC1
    ct = T[T.model.isin(CT_BASELINES + ["TMC_CT"])]
    if R.has("V4") and len(ct):
        v4 = T[T.model == "V4"].iloc[0]
        bc, bm = ct.loc[ct.clean_bacc.idxmax()], ct.loc[ct.MR_std.idxmax()]
        ok = (v4.clean_bacc >= bc.clean_bacc - 1.0) and (v4.MR_std >= bm.MR_std)
        V["SC1"] = (ok, f"V4 clean {v4.clean_bacc:.2f} vs best CT {bc.clean_bacc:.2f} ({bc.model}; paired delta "
                        f"{bc.clean_bacc_delta:+.2f} pp, 95% CI {bc.clean_bacc_ci_lo:+.2f} to {bc.clean_bacc_ci_hi:+.2f}; "
                        f"non-inferiority margin -1 pp); V4 MeanRobust {v4.MR_std:.2f} vs best CT {bm.MR_std:.2f} "
                        f"({bm.model}; delta {bm.MR_std_delta:+.2f}, Holm p {bm.MR_std_p_holm:.3g})")
    _fig_frontier(T, out)
    _fig_cd(R, out)
    _fig_per_subject(R, out)
    return T


def _fig_per_subject(R: Results, out: Path) -> None:
    """Every held-out subject: V4 vs the best corruption-trained baseline (paired lines)."""
    best = R.best_ct()
    if not (R.has("V4") and best):
        return
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.6))
    for ax, col, title in ((axes[0], "task6_balanced_accuracy", "Clean"), (axes[1], "MR_std", "Mean of 17 degradations")):
        a, b = R.subj(best, col) * 100, R.subj("V4", col) * 100
        common = a.index.intersection(b.index)
        for s in common:
            better = b[s] >= a[s]
            ax.plot([0, 1], [a[s], b[s]], color=SLOT[0] if better else SLOT[1], lw=0.8, alpha=0.8)
        ax.plot([0, 1], [a[common].mean(), b[common].mean()], color=INK, lw=2.0, marker="o", ms=4)
        ax.set_xticks([0, 1], [LABEL.get(best, best), LABEL["V4"]])
        ax.set_xlim(-0.25, 1.25)
        n_up = int((b[common] >= a[common]).sum())
        ax.set_title(f"{title}: higher in {n_up}/{len(common)}", loc="left")
    axes[0].set_ylabel("Six-class balanced accuracy (%)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=SLOT[0]), Line2D([], [], color=SLOT[1]), Line2D([], [], color=INK, lw=2, marker="o", ms=4)],
               [f"participant: {LABEL['V4']} higher", f"participant: {LABEL['V4']} lower", "mean"], loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_fig(fig, out, "F6c_per_subject")


# ============================================================================
# C6b — every condition, per-class results, confusion matrices
# ============================================================================
F4_PANELS = [("noise", "EEG"), ("noise", "EMG"), ("weak_signal", "EEG"), ("weak_signal", "EMG"), ("invalid", "ET"),
             ("channel_loss", "ET"), ("stuck", "EMG"), ("spikes", "EEG"), ("spikes", "EMG"), ("drift", "EMG"),
             ("gaze_offset", "ET"), ("desync", "ET")]


def c6b_conditions(R: Results, out: Path) -> pd.DataFrame:
    """All 60 evaluation conditions x every model (supplementary table) + where V4 wins or loses."""
    models = [m for m in PRIMARY + ABLATIONS + ["Concat3_Clean"] if R.has(m)]
    rows = []
    for sc in D.EVAL_MAIN:
        col = scen_cols([sc])[0]
        if col not in R.m:
            continue
        sp = D.SPECS[sc]
        for mdl in models:
            s = R.subj(mdl, col) * 100
            if s.empty:
                continue
            rows.append({"scenario": sc, "family": sp["family"], "split": sp["split"],
                         "modality": "+".join(C.MODALITIES[i] for i in sp["mods"]), "severity": sp["severity"],
                         "model": mdl, "mean": s.mean(), "sd": s.std(ddof=1), "n_subjects": s.size})
    L = pd.DataFrame(rows)
    if L.empty:
        return L
    L.to_csv(out / "tables" / "T1b_all_conditions_long.csv", index=False)
    L.pivot_table(index=["split", "family", "modality", "severity", "scenario"], columns="model",
                  values="mean").round(2).to_csv(out / "tables" / "T1b_all_conditions.csv")
    if R.has("V4"):
        cmp_rows = []
        for ref in [m for m in (R.best_ct(), "TMC_CT") if m and R.has(m)]:
            for sc in L.scenario.unique():
                col = scen_cols([sc])[0]
                pr = paired(R.subj("V4", col) * 100, R.subj(ref, col) * 100)
                cmp_rows.append({"reference": ref, "scenario": sc, "split": D.SPECS[sc]["split"], **pr})
        CMP = pd.DataFrame(cmp_rows)
        CMP["p_holm"] = holm_by(CMP, "p", ["reference"])          # family = all conditions vs one reference
        CMP.to_csv(out / "tables" / "T1b_v4_vs_baselines_by_condition.csv", index=False)
    _fig_robustness_curves(R, L, out)
    return L


def _fig_robustness_curves(R: Results, L: pd.DataFrame, out: Path) -> None:
    best = R.best_ct()
    show = [m for m in ("V4", "TMC_CT") if R.has(m)] + ([best] if best else [])
    panels = [(f, m) for f, m in F4_PANELS if ((L.family == f) & (L.modality == m)).any()]
    if not panels or not show:
        return
    plt = _mpl()
    ncol = 4
    nrow = int(math.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.75 * nrow + 0.4), squeeze=False, sharey=True)
    for ax, (fam, mod) in zip(axes.ravel(), panels):
        for mdl in show:
            g = L[(L.model == mdl) & (L.family == fam) & (L.modality == mod)].sort_values("severity")
            c0 = L[(L.model == mdl) & (L.scenario == "S0")]["mean"]
            x = np.r_[0.0, g.severity.to_numpy()]
            y = np.r_[c0.iloc[0] if len(c0) else np.nan, g["mean"].to_numpy()]
            col = BEST_CT_COLOR if mdl == best else MODEL_COLOR.get(mdl, MUTED)
            lab = LABEL.get(mdl, mdl) + (" (best corruption-trained)" if mdl == best else "")
            ax.plot(x, y, "-o", color=col, ms=3, lw=1.5 if mdl == "V4" else 1.1, label=lab)
        held = D.SPECS[L[(L.family == fam)].scenario.iloc[0]]["split"] == "heldout"
        ax.set_title(f"{mod} {fam.replace('_', ' ')}" + (" (held-out)" if held else ""), loc="left", fontsize=7.5)
        ax.axhline(100 * CHANCE6, color=MUTED, lw=0.6)
        ax.set_xlabel("severity (0 = clean)", fontsize=7)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for r_ in range(nrow):
        axes[r_, 0].set_ylabel("BAcc (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    save_fig(fig, out, "F4_robustness_curves")


def c6c_per_class(R: Results, out: Path) -> pd.DataFrame:
    """Per-class recall / precision / F1 and row-normalized confusion matrices (subject-averaged)."""
    from sklearn.metrics import confusion_matrix
    scs = ("S0", "ET_INVALID75", "S3", "MIXED_MODERATE")
    rows, cms = [], {}
    for mdl in [m for m in PRIMARY if R.has(m)]:
        for _, ft in R.fits(mdl).iterrows():
            lg = R.npz(mdl, int(ft.fold_id), int(ft.seed), "logits")
            if lg is None:
                continue
            y = lg["main__y_task"].astype(int)
            for sc in scs:
                k = f"main__{sc}__task"
                if k not in lg:
                    continue
                cm = confusion_matrix(y, lg[k].argmax(1), labels=list(range(6))).astype(float)
                rec = np.diag(cm) / cm.sum(1).clip(1)
                prec = np.diag(cm) / cm.sum(0).clip(1)
                f1 = np.where(rec + prec > 0, 2 * rec * prec / (rec + prec).clip(1e-12), 0.0)
                for c in range(6):
                    if cm[c].sum() > 0:
                        rows.append({"model": mdl, "subject": int(ft.subject), "scenario": sc, "class": CLASS_NAMES[c],
                                     "recall": rec[c] * 100, "precision": prec[c] * 100, "f1": f1[c] * 100})
                cms.setdefault((mdl, sc), {}).setdefault(int(ft.subject), []).append(cm / cm.sum(1, keepdims=True).clip(1))
    if not rows:
        return pd.DataFrame()
    P = pd.DataFrame(rows).groupby(["model", "scenario", "class", "subject"]).mean().reset_index()
    T = P.groupby(["model", "scenario", "class"])[["recall", "precision", "f1"]].mean().reset_index()
    T.to_csv(out / "tables" / "T1c_per_class.csv", index=False)
    best = R.best_ct()
    show = [m for m in ("V4", best) if m and (m, "S0") in cms]
    if show:
        plt = _mpl()
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seqblue", ["#ffffff"] + SEQ_BLUE)
        panels = [(m, sc) for m in show for sc in ("S0", "ET_INVALID75") if (m, sc) in cms]
        fig, axes = plt.subplots(1, len(panels), figsize=(1.85 * len(panels) + 0.4, 2.3), squeeze=False)
        for ax, (m, sc) in zip(axes.ravel(), panels):
            M = np.mean([np.mean(v, axis=0) for v in cms[(m, sc)].values()], axis=0) * 100
            ax.imshow(M, cmap=cmap, vmin=0, vmax=100)
            for i in range(6):
                for j in range(6):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if M[i, j] > 55 else INK)
            ax.set_xticks(range(6), CLASS_NAMES, rotation=45, ha="right", fontsize=6)
            ax.set_yticks(range(6), CLASS_NAMES if ax is axes[0, 0] else [""] * 6, fontsize=6)
            ax.set_title(f"{LABEL.get(m, m)}\n{'clean' if sc == 'S0' else '75 % gaze invalid'}", loc="left", fontsize=7)
            ax.grid(False)
        axes[0, 0].set_ylabel("True class")
        fig.supxlabel("Predicted class (row-normalized %, mean over subjects)", fontsize=7)
        fig.tight_layout()
        save_fig(fig, out, "S1_confusion_matrices")
    return T


FRONTIER_OFFSETS = {"V4": (-6, 6), "EMG_ET_CT": (5, 4),
                    "GatedFusion_CT": (5, -9), "MeanFusion_CT": (-5, -10), "LateFusion_CT": (-6, 4),
                    "TMC_CT": (5, 3), "EarlyFusion_CT": (5, 3), "Concat3_Clean": (5, 3)}


def _fig_frontier(T: pd.DataFrame, out: Path) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for _, r in T.iterrows():
        col = MODEL_COLOR.get(r.model, "#9b9a93")
        n = max(1, int(r.n_subjects))
        if np.isfinite(r.clean_bacc_sd) and np.isfinite(r.MR_std_sd):
            ax.errorbar([r.clean_bacc], [r.MR_std], xerr=[r.clean_bacc_sd / np.sqrt(n)],
                        yerr=[r.MR_std_sd / np.sqrt(n)], fmt="none", ecolor="#c3c2b7", elinewidth=0.8, zorder=2)
        clean_ref = str(r.model).endswith("_Clean")                     # clean-trained reference: open marker
        ax.plot([r.clean_bacc], [r.MR_std], "o", color=col, ms=6 if r.model == "V4" else 5, zorder=3,
                mec=col if clean_ref else "white", mfc="white" if clean_ref else col, mew=0.8)
        off = FRONTIER_OFFSETS.get(r.model, (4, 2))                    # hand-placed so labels do not collide
        ax.annotate(LABEL.get(r.model, r.model), (r.clean_bacc, r.MR_std), xytext=off, textcoords="offset points",
                    fontsize=6.5, color=INK if r.model == "V4" else INK2,
                    ha="right" if off[0] < 0 else "left")
    ax.set_xlabel("Clean six-class balanced accuracy (%)")
    ax.set_ylabel("Mean robust balanced accuracy (%)\n(17 standard conditions)")
    ax.set_title("Clean vs degraded accuracy; all baselines corruption-trained", loc="left")
    save_fig(fig, out, "F6_frontier")


def _fig_cd(R: Results, out: Path) -> None:
    mat = pd.DataFrame({m: R.subj(m, "MR_std") for m in PRIMARY if R.has(m)}).dropna()
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        return
    ranks = mat.rank(axis=1, ascending=False).mean().sort_values()
    cd = nemenyi_cd(mat.shape[1], mat.shape[0])
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(3.4, 0.25 * len(ranks) + 0.8))
    y = np.arange(len(ranks))[::-1]
    for yi, (m, r) in zip(y, ranks.items()):
        ax.plot([r], [yi], "o", color=MODEL_COLOR.get(m, "#9b9a93"), ms=5)
        ax.text(r + 0.15, yi, f"{LABEL.get(m, m)}  ({r:.2f})", va="center", fontsize=6.5, color=INK2)
    best = ranks.iloc[0]
    ax.plot([best, best + cd], [y[0] + 0.6] * 2, color=INK, lw=1.2)
    ax.text(best + cd / 2, y[0] + 0.85, f"CD = {cd:.2f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_yticks([])
    ax.set_xlabel("Average rank on mean robust accuracy (1 = best)")
    ax.set_xlim(0.5, len(ranks) + 3)
    ax.grid(axis="y", visible=False)
    save_fig(fig, out, "F6b_critical_difference")


# ============================================================================
# Reliability scores per fit (V4 family, TMC, raw-feature LR)
# ============================================================================
SINGLE_MOD_SCEN = [s for s in D.EVAL_MAIN
                   if D.SPECS[s]["split"] in ("std", "real", "heldout") and len(D.SPECS[s]["mods"]) == 1]


def reliability_score(R: Results, model: str, fold: int, seed: int, set_name: str, sc: str) -> Optional[np.ndarray]:
    """(N,3) 'trust' score per sensor (higher = more reliable). None if unavailable."""
    dg = R.npz(model, fold, seed, "diag")
    if dg is None:
        return None
    if f"{set_name}__{sc}__r" in dg:
        return dg[f"{set_name}__{sc}__r"]
    if f"{set_name}__{sc}__u_view" in dg:                    # TMC: per-sensor vacuity
        return 1.0 - dg[f"{set_name}__{sc}__u_view"]
    return None


def raw_lr_scores(R: Results) -> Dict[int, Dict[str, np.ndarray]]:
    """Cross-fitted logistic regression on the 5 raw quality features of each sensor.

    For held-out subject s, one model per sensor is trained on the OTHER subjects'
    windows: clean (S0) vs the seen degradation families of that sensor. Output is a
    'trust' score 1 - P(corrupted) for every scenario of subject s.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    folds = sorted(R.m.fold_id.unique())
    Q = {f: R.quality(f) for f in folds}
    Q = {f: q for f, q in Q.items() if q is not None}
    seen = [s for s in SINGLE_MOD_SCEN if D.SPECS[s]["split"] in ("std", "real")]
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for f in Q:
        others = [g for g in Q if g != f]
        if not others:
            continue
        res: Dict[str, np.ndarray] = {}
        models = {}
        for mi, m in enumerate(C.MODALITIES):
            Xs, ys = [], []
            for g in others:
                q = Q[g]
                rng = np.random.default_rng(g)
                c = q["main__S0__quality"][:, mi, :]
                Xs.append(c)
                ys.append(np.zeros(len(c)))
                for s in seen:
                    if mi in D.SPECS[s]["mods"] and f"main__{s}__quality" in q:
                        x = q[f"main__{s}__quality"][:, mi, :]
                        x = x[rng.choice(len(x), size=min(len(x), max(1, len(c) // 3)), replace=False)]
                        Xs.append(x)
                        ys.append(np.ones(len(x)))
            X, y = np.concatenate(Xs), np.concatenate(ys)
            if len(np.unique(y)) < 2:
                continue
            models[mi] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X, y)
        for key in Q[f]:
            if key.endswith("__quality"):
                setsc = key[: -len("__quality")]
                q = Q[f][key]
                tr = np.ones((len(q), 3))
                for mi, mdl in models.items():
                    tr[:, mi] = 1.0 - mdl.predict_proba(q[:, mi, :])[:, 1]
                res[setsc] = tr
        out[f] = res
    return out


def c2_c3_reliability(R: Results, out: Path, V: Dict, lr: Dict[int, Dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    systems = [m for m in REL_MODELS + ["TMC_CT"] if R.has(m)] + (["RAW_LR"] if lr else [])
    for sysname in systems:
        fits = R.fits("V4" if sysname == "RAW_LR" else sysname)
        if sysname == "RAW_LR":
            fits = fits.drop_duplicates("fold_id")
        for _, ft in fits.iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            q = R.quality(f)
            if sysname == "RAW_LR":
                get = lambda sc, st="main": lr.get(f, {}).get(f"{st}__{sc}")  # noqa: E731
            else:
                get = lambda sc, st="main": reliability_score(R, sysname, f, s, st, sc)  # noqa: E731
            clean = get("S0")
            if clean is None:
                continue
            # predictions that go with this trust score (RAW_LR is model-free: use V4's)
            lg = R.npz("V4" if sysname == "RAW_LR" else sysname, f, s, "logits")
            y = lg["main__y_task"] if lg is not None else None
            conf0 = np.median(softmax(lg["main__S0__task"]).max(1)) if lg is not None else np.nan
            seen_c, held_c = cause_scenarios(R, f)
            for sc in SINGLE_MOD_SCEN:
                sco = get(sc)
                if sco is None:
                    continue
                mi = D.SPECS[sc]["mods"][0]
                sel = np.ones(len(sco), bool)
                if q is not None and f"main__{sc}__flag" in q:
                    sel = q[f"main__{sc}__flag"].astype(bool) | (D.SPECS[sc]["family"] != "desync")
                tgt = q[f"main__{sc}__target"][:, mi] if (q is not None and f"main__{sc}__target" in q) else None
                others = [j for j in range(3) if j != mi]
                # localization: is the least-trusted present sensor the damaged one? (chance 1/3)
                pres = sco[sel] > 0 if sysname != "RAW_LR" else np.ones_like(sco[sel], bool)
                masked = np.where(pres, sco[sel], np.inf)
                # degraded windows the model still decides correctly with typical confidence
                conf_ok = np.zeros(len(sco), bool)
                if lg is not None and f"main__{sc}__task" in lg:
                    pz = softmax(lg[f"main__{sc}__task"])
                    conf_ok = (pz.argmax(1) == y) & (pz.max(1) >= conf0)
                sc_conf = sel & conf_ok
                rows.append({"system": sysname, "fold": f, "seed": s, "subject": int(ft.subject), "scenario": sc,
                             "family": D.SPECS[sc]["family"], "split": D.SPECS[sc]["split"], "modality": C.MODALITIES[mi],
                             "severity": D.SPECS[sc]["severity"], "damaging": sc in seen_c or sc in held_c,
                             "mean_r": float(np.mean(sco[sel, mi])),
                             "clean_r": float(np.mean(clean[:, mi])), "auroc": auroc(-sco[sel, mi], -clean[:, mi]),
                             "auprc": auprc(-sco[sel, mi], -clean[:, mi]),
                             "loc_acc": float(np.mean(np.argmin(masked, axis=1) == mi)),
                             "coll_drop": float(np.mean([clean[:, j].mean() - sco[sel, j].mean() for j in others])),
                             "coll_auroc": float(np.nanmean([auroc(-sco[sel, j], -clean[:, j]) for j in others])),
                             "auroc_confident": auroc(-sco[sc_conf, mi], -clean[:, mi]) if sc_conf.sum() >= 10 else np.nan,
                             "share_confident": float(sc_conf[sel].mean()),
                             "mae_target": float(np.mean(np.abs(sco[sel, mi] - tgt[sel]))) if (
                                 tgt is not None and D.SPECS[sc]["split"] != "heldout") else np.nan})
    if not rows:
        return pd.DataFrame()
    L = pd.DataFrame(rows)
    per_subj = L.groupby(["system", "subject", "scenario", "family", "split", "modality", "severity", "damaging"]).mean(
        numeric_only=True).reset_index()
    T3 = per_subj.groupby(["system", "scenario", "family", "split", "modality", "severity", "damaging"]).agg(
        auroc=("auroc", "mean"), auroc_sd=("auroc", "std"), auprc=("auprc", "mean"), loc_acc=("loc_acc", "mean"),
        coll_drop=("coll_drop", "mean"), coll_auroc=("coll_auroc", "mean"), auroc_confident=("auroc_confident", "mean"),
        share_confident=("share_confident", "mean"), mean_r=("mean_r", "mean"), clean_r=("clean_r", "mean"),
        mae_target=("mae_target", "mean"), n_subjects=("subject", "nunique")).reset_index()
    T3.to_csv(out / "tables" / "T3_reliability_by_scenario.csv", index=False)

    # Spearman(r, severity) inside each family, per fit, including the clean point.
    sp_rows = []
    for (sysname, f, s, fam, mod), g in L.groupby(["system", "fold", "seed", "family", "modality"]):
        sev = np.concatenate([[0.0], g.severity.to_numpy()])
        mr = np.concatenate([[g.clean_r.iloc[0]], g.mean_r.to_numpy()])
        if len(g) >= 2:
            sp_rows.append({"system": sysname, "family": fam, "modality": mod, "split": g.split.iloc[0],
                            "subject": int(g.subject.iloc[0]), "spearman": spearman(sev, mr, min_n=3)})
    SP = pd.DataFrame(sp_rows)
    summ = per_subj.groupby(["system", "split"]).auroc.mean().unstack()
    summ.columns = [f"auroc_{c}" for c in summ.columns]
    if len(SP):
        summ = summ.join(SP.groupby(["system", "split"]).spearman.mean().unstack().add_prefix("spearman_"))
    for met in ("auprc", "coll_drop", "coll_auroc", "auroc_confident"):
        summ = summ.join(per_subj.groupby(["system", "split"])[met].mean().unstack().add_prefix(f"{met}_"))
    dmg = per_subj[per_subj.damaging]                      # localization only where the damage is substantial
    summ = summ.join(dmg.groupby(["system", "split"]).loc_acc.mean().unstack().add_prefix("loc_acc_damaging_"))
    summ.to_csv(out / "tables" / "T3b_reliability_summary.csv")

    # Paired tests on per-subject AUROC / localization: V4 vs every other trust score (Holm within metric x split)
    ps = per_subj.assign(group=np.where(per_subj.split == "heldout", "heldout", "seen"))
    test_rows = []
    if "V4" in set(ps.system):
        for met, frame in (("auroc", ps), ("auprc", ps), ("loc_acc", ps[ps.damaging]), ("coll_drop", ps)):
            for grp in ("seen", "heldout"):
                G = frame[frame.group == grp].groupby(["system", "subject"])[met].mean()
                if "V4" not in G.index.get_level_values(0):
                    continue
                for other in [x for x in G.index.get_level_values(0).unique() if x != "V4"]:
                    test_rows.append({"metric": met, "group": grp, "comparator": other,
                                      **paired(G.loc["V4"], G.loc[other])})
    TT = pd.DataFrame(test_rows)
    if len(TT):
        TT["p_holm"] = holm_by(TT, "p", ["metric", "group"])
        TT.to_csv(out / "tables" / "T3d_reliability_tests.csv", index=False)

    # clean r by class and on transition windows (intent independence)
    inv_rows = []
    for sysname in [m for m in REL_MODELS + ["TMC_CT"] if R.has(m)]:
        for _, ft in R.fits(sysname).iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            lg = R.npz(sysname, f, s, "logits")
            cl = reliability_score(R, sysname, f, s, "main", "S0")
            ex = reliability_score(R, sysname, f, s, "extra", "S0")
            if cl is None or lg is None:
                continue
            row = {"system": sysname, "subject": int(ft.subject)}
            yt = lg["main__y_task"]
            for mi, m in enumerate(C.MODALITIES):
                row[f"clean_r_{m}"] = float(cl[:, mi].mean())
                for k in range(6):
                    if (yt == k).any():
                        row[f"clean_r_{m}_class{k}"] = float(cl[yt == k, mi].mean())
            if ex is not None and R.extra_manifest is not None:
                em = R.extra_manifest.set_index("window_id").reindex(lg["extra__window_id"])
                tr = (em["kind"].to_numpy() == "transition")
                low = (em["kind"].to_numpy() == "low_et")
                for mi, m in enumerate(C.MODALITIES):
                    if tr.any():
                        row[f"transition_r_{m}"] = float(ex[tr, mi].mean())
                        row[f"auroc_transition_vs_clean_{m}"] = auroc(-ex[tr, mi], -cl[:, mi])
                if low.any():
                    cov = em["cov_et"].to_numpy()[low]
                    row["lowET_spearman_r_vs_cov"] = spearman(ex[low, 2], cov)
                    row["lowET_auroc_vs_clean"] = auroc(-ex[low, 2], -cl[:, 2])
                    row["lowET_mean_r"] = float(ex[low, 2].mean())
            inv_rows.append(row)
    INV = pd.DataFrame(inv_rows)
    if len(INV):
        INVsub = INV.groupby(["system", "subject"]).mean()
        INVs = INVsub.groupby("system").mean()
        INVs.to_csv(out / "tables" / "T3c_reliability_clean_transition_realET.csv")
        # Equivalence (TOST via 90 % bootstrap CI): r on clean transition windows = r on clean pure windows, +/-0.02
        eq_rows = []
        for sysname, g in INVsub.groupby(level=0):
            for m in C.MODALITIES:
                if f"transition_r_{m}" not in g:
                    continue
                d = (g[f"transition_r_{m}"] - g[f"clean_r_{m}"]).dropna()
                lo, hi = boot_ci(d, level=0.90)
                eq_rows.append({"system": sysname, "modality": m, "mean_diff": d.mean(), "ci90_lo": lo, "ci90_hi": hi,
                                "equivalent_within_0.02": bool(np.isfinite(lo) and lo >= -0.02 and hi <= 0.02),
                                "n_subjects": len(d)})
        if eq_rows:
            pd.DataFrame(eq_rows).to_csv(out / "tables" / "T3c_equivalence_transition_vs_clean.csv", index=False)
        # Real eye-tracker loss (12,094 windows): per-subject Spearman with real coverage, CI, subjects > 0
        if "lowET_spearman_r_vs_cov" in INVsub:
            re_rows = []
            for sysname, g in INVsub.groupby(level=0):
                sp_ = g["lowET_spearman_r_vs_cov"].dropna()
                lo, hi = boot_ci(sp_)
                au = g.get("lowET_auroc_vs_clean", pd.Series(dtype=float)).dropna()
                re_rows.append({"system": sysname, "spearman_mean": sp_.mean(), "ci_lo": lo, "ci_hi": hi,
                                "subjects_positive": int((sp_ > 0).sum()), "n_subjects": len(sp_),
                                "auroc_lowET_vs_clean": au.mean(), "auroc_ci_lo": boot_ci(au)[0], "auroc_ci_hi": boot_ci(au)[1]})
            pd.DataFrame(re_rows).to_csv(out / "tables" / "T3e_real_et_loss.csv", index=False)
    else:
        INVs = pd.DataFrame()

    # SC2 / SC3 / SC4(real ET)
    if "V4" in summ.index:
        clean_ok = all(INVs.loc["V4", f"clean_r_{m}"] >= 0.95 for m in C.MODALITIES) if "V4" in INVs.index else False
        trans_ok = all(abs(INVs.loc["V4", f"transition_r_{m}"] - INVs.loc["V4", f"clean_r_{m}"]) <= 0.02
                       for m in C.MODALITIES) if ("V4" in INVs.index and "transition_r_ET" in INVs) else False
        sp_seen = SP[(SP.system == "V4") & (SP.split.isin(["std", "real"]))].groupby("family").spearman.mean()
        sp_ok = bool(len(sp_seen)) and bool((sp_seen <= -0.6).all())
        V["SC2"] = (clean_ok and trans_ok and sp_ok,
                    f"clean r>=0.95: {clean_ok}; |r(transition)-r(clean)|<=0.02: {trans_ok}; "
                    f"Spearman<=-0.6 in every seen family: {sp_ok} (worst {sp_seen.max() if len(sp_seen) else np.nan:.2f})")
        ho = summ.get("auroc_heldout", pd.Series(dtype=float))
        if len(ho) and "V4" in ho:
            others = {"RAW_LR": ho.get("RAW_LR", np.nan), "earlier": SC3_EARLIER_MODEL_AUROC}
            ok = all(ho["V4"] >= v for v in others.values() if np.isfinite(v))
            V["SC3"] = (ok, "held-out-family AUROC: V4 {:.3f} | raw-feature LR {:.3f} | earlier model (prespecified "
                            "comparator, not in this code) {:.3f}".format(ho["V4"], others["RAW_LR"], others["earlier"]))
        if "V4" in INVs.index and "lowET_spearman_r_vs_cov" in INVs:
            v = INVs.loc["V4", "lowET_spearman_r_vs_cov"]
            V["SC4"] = (bool(v >= 0.3), f"Spearman(r_ET, real ET coverage) on real low-ET windows = {v:.3f}")
        # SC11 (RQ3): the damaged sensor is the one flagged, and undamaged sensors are not suppressed
        loc = summ.loc["V4"].get("loc_acc_damaging_std", np.nan), summ.loc["V4"].get("loc_acc_damaging_real", np.nan)
        loc_seen = float(np.nanmean(loc)) if np.isfinite(loc).any() else np.nan
        coll = float(np.nanmean([summ.loc["V4"].get("coll_drop_std", np.nan), summ.loc["V4"].get("coll_drop_real", np.nan)]))
        if np.isfinite(loc_seen) and np.isfinite(coll):
            V["SC11"] = (bool(loc_seen >= 0.80 and coll <= 0.05),
                         f"lowest-r sensor = damaged sensor in {loc_seen * 100:.1f} % of damaged windows (>=80 %); "
                         f"undamaged sensors' r drops by {coll:.3f} (<=0.05); held-out localization "
                         f"{summ.loc['V4'].get('loc_acc_damaging_heldout', np.nan) * 100:.1f} %")
    PER_SUBJECT["reliability"] = per_subj
    _fig_reliability(T3, out)
    return T3


def _fig_reliability(T3: pd.DataFrame, out: Path) -> None:
    if T3.empty:
        return
    plt = _mpl()
    fams = [("noise", "EMG"), ("weak_signal", "EMG"), ("stuck", "EMG"), ("invalid", "ET"), ("channel_loss", "ET"),
            ("spikes", "EEG"), ("drift", "EMG"), ("gaze_offset", "ET"), ("desync", "ET")]
    fams = [f for f in fams if ((T3.family == f[0]) & (T3.modality == f[1])).any()]
    if not fams:
        return
    n = len(fams)
    cols = 3
    rows_ = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(6.8, 1.9 * rows_), squeeze=False)
    systems = [s for s in ("V4", "TMC_CT", "RAW_LR") if s in set(T3.system)]
    for ax, (fam, mod) in zip(axes.ravel(), fams):
        for sname in systems:
            g = T3[(T3.system == sname) & (T3.family == fam) & (T3.modality == mod)].sort_values("severity")
            if g.empty:
                continue
            ax.plot(g.severity, g.auroc, "-o", color=MODEL_COLOR.get(sname, MUTED), label=LABEL.get(sname, sname), ms=3.5)
        held = T3[(T3.family == fam)].split.iloc[0] == "heldout"
        ax.set_title(f"{mod} {fam.replace('_', ' ')}" + ("  (held-out)" if held else ""), loc="left", fontsize=7.5)
        ax.set_ylim(0.0, 1.02)
        ax.axhline(0.5, color=MUTED, lw=0.6)
        ax.set_xlabel("severity", fontsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for r_ in range(rows_):
        axes[r_, 0].set_ylabel("AUROC (damaged vs clean)")
    h, l = axes[0, 0].get_legend_handles_labels()
    # legend on its own row above the panels (the old suptitle + legend shared one line and overlapped)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(h, l, loc="upper center", ncol=max(1, len(l)), bbox_to_anchor=(0.5, 1.0))
    save_fig(fig, out, "F3_reliability_detection")


# ============================================================================
# C4 — separation of sensor problems from intent uncertainty (2x2)
# ============================================================================
EXTRA_DEG = [s for s in D.EVAL_EXTRA if s != "S0"]


def cause_scenarios(R: Results, fold: int) -> Tuple[List[str], List[str]]:
    """Degradations used for the 2x2 / cause attribution (pre-declared with criterion SC5).

    Seen families: scenarios that damage at least 25 % of a sensor's signal (integrity target <= 0.75 for the
    damaged sensor). Near-harmless settings such as 20 dB noise (target 0.99) are excluded because no trust
    score can or should separate them from clean windows. Held-out families: the strongest level of each.
    Removal (S1-S6) is excluded: an absent sensor is trivially known from its mask.
    """
    q = R.quality(fold)
    seen = []
    for s in D.EVAL_MAIN:
        sp = D.SPECS[s]
        if sp["split"] not in ("std", "real") or not sp["mods"]:
            continue
        if q is not None and f"main__{s}__target" in q:
            t = q[f"main__{s}__target"]
            worst = min(float(t[:, mi].mean()) for mi in sp["mods"])
        else:
            vals = [v for v in sp["target"].values() if v is not None]
            worst = min(vals) if vals else 0.0
        if worst <= 0.75:
            seen.append(s)
    held: Dict[str, Tuple[float, str]] = {}
    for s in D.EVAL_MAIN:
        sp = D.SPECS[s]
        if sp["split"] == "heldout" and (sp["family"] not in held or sp["severity"] > held[sp["family"]][0]):
            held[sp["family"]] = (sp["severity"], s)
    return seen, [v[1] for v in held.values()]


def _flags(R: Results, sysname: str, f: int, s: int, set_name: str, sc: str, lr) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(sensor_flag, intent_flag, conf_flag) for one evaluation set/scenario; higher = more suspicious."""
    base = "V4" if sysname in ("CONF", "RAW_LR") else sysname
    lg = R.npz(base, f, s, "logits")
    if lg is None or f"{set_name}__{sc}__task" not in lg:
        return None
    p = softmax(lg[f"{set_name}__{sc}__task"])
    conf = 1.0 - p.max(1)
    dg = R.npz(base, f, s, "diag") or {}
    if sysname == "CONF":
        return conf, conf, conf
    if sysname == "RAW_LR":
        tr = lr.get(f, {}).get(f"{set_name}__{sc}")
        if tr is None:
            return None
        return 1.0 - tr.min(1), conf, conf
    if f"{set_name}__{sc}__r" in dg:
        r = dg[f"{set_name}__{sc}__r"].copy()
        pres = r > 0
        r[~pres] = 1.0                                       # absent sensors are not "unreliable", they are absent
        sensor = 1.0 - r.min(1)
        intent = dg.get(f"{set_name}__{sc}__diss6", conf)
        return sensor, intent, conf
    if f"{set_name}__{sc}__u_view" in dg:
        uv = dg[f"{set_name}__{sc}__u_view"]
        return uv.max(1), dg.get(f"{set_name}__{sc}__diss6", conf), conf
    return None


def c4_separation(R: Results, out: Path, V: Dict, lr) -> pd.DataFrame:
    if R.extra_manifest is None:
        return pd.DataFrame()
    em_all = R.extra_manifest.set_index("window_id")
    systems = [m for m in ["V4"] + ABLATIONS + ["TMC_CT"] if R.has(m)] + ["CONF"] + (["RAW_LR"] if lr else [])
    rows, cells = [], []
    defer: Dict[Tuple[str, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    rng_d = np.random.default_rng(0)
    for sysname in systems:
        base = "V4" if sysname in ("CONF", "RAW_LR") else sysname
        for _, ft in R.fits(base).iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            lg = R.npz(base, f, s, "logits")
            if lg is None or "extra__window_id" not in lg:
                continue
            em = em_all.reindex(lg["extra__window_id"])
            tr = (em["kind"].to_numpy() == "transition")
            cc = _flags(R, sysname, f, s, "main", "S0", lr)
            ci = _flags(R, sysname, f, s, "extra", "S0", lr)
            if cc is None or ci is None or not tr.any():
                continue
            ci = tuple(a[tr] for a in ci)
            dc_seen, dc_held = [], []
            seen_sc, held_sc = cause_scenarios(R, f)
            q = R.quality(f)
            for sc in seen_sc + held_sc:
                fl = _flags(R, sysname, f, s, "main", sc, lr)
                if fl is not None and D.SPECS[sc]["family"] == "desync" and q is not None and f"main__{sc}__flag" in q:
                    keep = q[f"main__{sc}__flag"].astype(bool)          # only windows that were really shifted
                    fl = tuple(a[keep] for a in fl)
                if fl is not None:
                    (dc_held if sc in held_sc else dc_seen).append(fl)
            di = []
            for sc in EXTRA_DEG:
                fl = _flags(R, sysname, f, s, "extra", sc, lr)
                if fl is not None:
                    di.append(tuple(a[tr] for a in fl))
            if not dc_seen:
                continue
            cat = lambda L, i: np.concatenate([x[i] for x in L]) if L else np.array([])  # noqa: E731
            dcs = (cat(dc_seen, 0), cat(dc_seen, 1), cat(dc_seen, 2))
            dch = (cat(dc_held, 0), cat(dc_held, 1), cat(dc_held, 2))
            dii = (cat(di, 0), cat(di, 1), cat(di, 2))
            row = {"system": sysname, "subject": int(ft.subject), "fold": f, "seed": s,
                   "sensor_auc_deg_vs_clean": auroc(dcs[0], cc[0]),
                   "sensor_auc_heldout_vs_clean": auroc(dch[0], cc[0]),
                   "sensor_auc_transition_vs_clean": auroc(ci[0], cc[0]),
                   "intent_auc_transition_vs_clean": auroc(ci[1], cc[1]),
                   "intent_auc_deg_vs_clean": auroc(dcs[1], cc[1]),
                   "cause_auc_seen": auroc(dcs[0], ci[0]), "cause_auc_heldout": auroc(dch[0], ci[0]),
                   "cause_auc_conf_seen": auroc(dcs[2], ci[2])}
            # low-confidence subset: windows the model is unsure about, from both off-diagonal cells
            thr = np.quantile(np.concatenate([cc[2], dcs[2], ci[2]]), 0.75)
            row["cause_auc_lowconf"] = auroc(dcs[0][dcs[2] >= thr], ci[0][ci[2] >= thr])
            row["cause_auc_conf_lowconf"] = auroc(dcs[2][dcs[2] >= thr], ci[2][ci[2] >= thr])
            rows.append(row)
            # deferred (least confident) windows: sensor flag + true cause (1 = sensor, 0 = intent), subsampled
            fs_, fi_ = dcs[0][dcs[2] >= thr], ci[0][ci[2] >= thr]
            fs_ = fs_[rng_d.permutation(len(fs_))[:2000]]
            fi_ = fi_[rng_d.permutation(len(fi_))[:2000]]
            defer.setdefault((sysname, int(ft.subject)), []).append(
                (np.r_[fs_, fi_].astype(np.float32), np.r_[np.ones(len(fs_)), np.zeros(len(fi_))].astype(np.int8)))
            for cell, fl in (("clean|clear", cc), ("degraded|clear", dcs), ("clean|changing", ci), ("degraded|changing", dii)):
                if len(fl[0]):
                    cells.append({"system": sysname, "subject": int(ft.subject), "cell": cell,
                                  "sensor_flag": float(np.mean(fl[0])), "intent_flag": float(np.mean(fl[1]))})
    if not rows:
        return pd.DataFrame()
    S = pd.DataFrame(rows).groupby(["system", "subject"]).mean(numeric_only=True).reset_index()
    T4 = S.groupby("system").mean(numeric_only=True).drop(columns=["subject", "fold", "seed"], errors="ignore")
    T4["n_subjects"] = S.groupby("system").subject.nunique()
    T4.to_csv(out / "tables" / "T4_separation.csv")
    CELLS = pd.DataFrame(cells).groupby(["system", "subject", "cell"]).mean().reset_index()
    CELLS.groupby(["system", "cell"])[["sensor_flag", "intent_flag"]].mean().to_csv(out / "tables" / "T4b_2x2_cells.csv")
    if "V4" in T4.index:
        v = T4.loc["V4"]
        ok = (v.cause_auc_seen >= 0.85 and v.cause_auc_seen >= v.cause_auc_conf_seen + 0.15
              and v.sensor_auc_transition_vs_clean <= 0.60 and v.intent_auc_transition_vs_clean >= 0.70)
        V["SC5"] = (bool(ok), f"cause AUROC {v.cause_auc_seen:.3f} (confidence-only {v.cause_auc_conf_seen:.3f}); "
                              f"sensor flag transition-vs-clean {v.sensor_auc_transition_vs_clean:.3f} (<=0.60); "
                              f"intent flag transition-vs-clean {v.intent_auc_transition_vs_clean:.3f} (>=0.70); "
                              f"held-out cause AUROC {v.cause_auc_heldout:.3f}")
    # Paired per-subject tests: V4 vs every other system (Holm within metric)
    if "V4" in set(S.system):
        Si = S.set_index(["system", "subject"])
        tr = []
        for met in ("cause_auc_seen", "cause_auc_heldout", "cause_auc_lowconf", "intent_auc_transition_vs_clean",
                    "sensor_auc_transition_vs_clean", "sensor_auc_deg_vs_clean"):
            for other in [x for x in S.system.unique() if x != "V4"]:
                tr.append({"metric": met, "comparator": other, **paired(Si.loc["V4"][met], Si.loc[other][met])})
        TR4 = pd.DataFrame(tr)
        TR4["p_holm"] = holm_by(TR4, "p", ["metric"])
        TR4.to_csv(out / "tables" / "T4c_separation_tests.csv", index=False)
    # Deferral reasons: among the least confident windows, does "sensor" vs "intent" name the true cause?
    # Threshold on the sensor flag is fitted on the OTHER subjects (cross-fitted), then applied to the subject.
    dr = []
    for sysname in {k[0] for k in defer}:
        subs = sorted(k[1] for k in defer if k[0] == sysname)
        data = {s_: (np.concatenate([a for a, _ in defer[(sysname, s_)]]), np.concatenate([b for _, b in defer[(sysname, s_)]]))
                for s_ in subs}
        for s_ in subs:
            others = [o for o in subs if o != s_]
            if not others:
                continue
            fx = np.concatenate([data[o][0] for o in others])
            lx = np.concatenate([data[o][1] for o in others])
            if len(np.unique(lx)) < 2:
                continue
            cand = np.unique(np.quantile(fx, np.linspace(0, 1, 101)))
            bacc = [0.5 * ((fx[lx == 1] > t).mean() + (fx[lx == 0] <= t).mean()) for t in cand]
            tau = cand[int(np.argmax(bacc))]
            f0, l0 = data[s_]
            if len(np.unique(l0)) < 2:
                continue
            dr.append({"system": sysname, "subject": s_, "threshold": float(tau),
                       "reason_bacc": 0.5 * ((f0[l0 == 1] > tau).mean() + (f0[l0 == 0] <= tau).mean()),
                       "reason_sensor_recall": float((f0[l0 == 1] > tau).mean()),
                       "reason_intent_recall": float((f0[l0 == 0] <= tau).mean())})
    if dr:
        DR = pd.DataFrame(dr)
        DRs = DR.groupby("system")[["reason_bacc", "reason_sensor_recall", "reason_intent_recall", "threshold"]].mean()
        DRs["n_subjects"] = DR.groupby("system").subject.nunique()
        if "V4" in DRs.index:
            g = DR.set_index(["system", "subject"]).reason_bacc
            for other in [x for x in DRs.index if x != "V4"]:
                pr = paired(g.loc["V4"], g.loc[other])
                DRs.loc[other, "delta_V4_minus_this"], DRs.loc[other, "p"] = pr["delta"], pr["p"]
            DRs["p_holm"] = C.holm(DRs["p"].tolist()) if "p" in DRs else np.nan
        DRs.to_csv(out / "tables" / "T4e_deferral_reasons.csv")
    _fig_2x2(CELLS, T4, out)
    PER_SUBJECT["separation"] = S
    return T4


def _fig_2x2(CELLS: pd.DataFrame, T4: pd.DataFrame, out: Path) -> None:
    if "V4" not in set(CELLS.system):
        return
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    g = CELLS[CELLS.system == "V4"].groupby("cell")[["sensor_flag", "intent_flag"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, col, title in ((axes[0], "sensor_flag", "Sensor flag (1 - min r)"), (axes[1], "intent_flag", "Intent flag (dissonance)")):
        M = np.full((2, 2), np.nan)
        for i, intent in enumerate(("clear", "changing")):
            for j, sens in enumerate(("clean", "degraded")):
                key = f"{sens}|{intent}"
                if key in g.index:
                    M[i, j] = g.loc[key, col]
        ax.imshow(M, cmap=cmap, vmin=0.0, vmax=1.0)          # same scale in both panels: same colour = same value
        for i in range(2):
            for j in range(2):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if M[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["sensors\nclean", "sensor\ndegraded"])
        ax.set_yticks([0, 1], ["intent\nclear", "intent\nchanging"])
        ax.set_title(title, loc="left")
        ax.grid(False)
    ax = axes[2]
    systems = [s for s in ("V4", "TMC_CT", "RAW_LR", "CONF") if s in T4.index]
    vals = [T4.loc[s, "cause_auc_seen"] for s in systems]
    ax.barh(range(len(systems))[::-1], vals, color=[MODEL_COLOR.get(s, MUTED) for s in systems], height=0.6)
    for yi, v in zip(range(len(systems))[::-1], vals):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(systems))[::-1], [LABEL.get(s, s) for s in systems])
    ax.set_xlim(0.0, 1.08)
    ax.axvline(0.5, color=MUTED, lw=0.6)
    ax.set_xlabel("Cause AUROC (damaged sensor vs\nchanging intent; 0.5 = chance)")
    ax.set_title("Telling the two causes apart", loc="left")
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out, "F5_separation_2x2")


# ============================================================================
# C1 — selectivity: does each uncertainty readout answer only its own question?
# ============================================================================
MISLEADING = ("ET_GAZEOFF3", "ET_DESYNC1000")        # the damaged sensor still gives confident (wrong) evidence
CAUSES = ("degraded (seen)", "degraded (held-out)", "misleading gaze", "sensor removed", "intent changing")


def _readouts(R: Results, sysname: str, f: int, s: int, set_name: str, sc: str) -> Optional[Dict[str, np.ndarray]]:
    lg = R.npz(sysname, f, s, "logits")
    if lg is None or f"{set_name}__{sc}__task" not in lg:
        return None
    out = {"1 - max p": 1.0 - softmax(lg[f"{set_name}__{sc}__task"]).max(1)}
    dg = R.npz(sysname, f, s, "diag") or {}
    k = f"{set_name}__{sc}__"
    if k + "r" in dg:
        r = dg[k + "r"].copy()
        r[r <= 0] = 1.0                                     # absent is not unreliable
        out["sensor flag (1 - min r)"] = 1.0 - r.min(1)
        for name, key in (("sensor uncertainty (u_sensor)", "u_sensor"), ("intent ambiguity (dissonance)", "diss6"),
                          ("sensor conflict", "conflict"), ("vacuity (u)", "u")):
            if k + key in dg:
                out[name] = dg[k + key]
    elif k + "u_view" in dg:                                # TMC
        out["sensor flag (max view vacuity)"] = dg[k + "u_view"].max(1)
        for name, key in (("intent ambiguity (dissonance)", "diss6"), ("vacuity (u)", "u")):
            if k + key in dg:
                out[name] = dg[k + key]
    return out


def c1_selectivity(R: Results, out: Path) -> pd.DataFrame:
    if R.extra_manifest is None:
        return pd.DataFrame()
    em_all = R.extra_manifest.set_index("window_id")
    best = R.best_ct()
    systems = [m for m in ("V4", "TMC_CT", best) if m and R.has(m)]
    rows = []
    for sysname in systems:
        for _, ft in R.fits(sysname).iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            clean = _readouts(R, sysname, f, s, "main", "S0")
            lg = R.npz(sysname, f, s, "logits")
            if clean is None or lg is None or "extra__window_id" not in lg:
                continue
            seen_c, held_c = cause_scenarios(R, f)
            groups = {"degraded (seen)": [("main", x) for x in seen_c], "degraded (held-out)": [("main", x) for x in held_c],
                      "misleading gaze": [("main", x) for x in MISLEADING], "sensor removed": [("main", x) for x in ("S1", "S2", "S3")]}
            tr = em_all.reindex(lg["extra__window_id"])["kind"].to_numpy() == "transition"
            q = R.quality(f)

            def part(st, x):
                ro = _readouts(R, sysname, f, s, st, x)
                if ro is not None and D.SPECS[x]["family"] == "desync" and q is not None and f"{st}__{x}__flag" in q:
                    keep = q[f"{st}__{x}__flag"].astype(bool)          # only the windows that were really shifted
                    ro = {k: v[keep] for k, v in ro.items()}
                return ro
            for cause in CAUSES:
                if cause == "intent changing":
                    ro = _readouts(R, sysname, f, s, "extra", "S0")
                    parts = [{k: v[tr] for k, v in ro.items()}] if ro is not None and tr.any() else []
                else:
                    parts = [p for p in (part(st, x) for st, x in groups[cause]) if p is not None]
                if not parts:
                    continue
                for name in clean:
                    vals = [p[name] for p in parts if name in p]
                    if vals:
                        rows.append({"system": sysname, "subject": int(ft.subject), "readout": name, "cause": cause,
                                     "auroc": auroc(np.concatenate(vals), clean[name])})
    if not rows:
        return pd.DataFrame()
    L = pd.DataFrame(rows).groupby(["system", "readout", "cause", "subject"]).auroc.mean().reset_index()
    T = L.groupby(["system", "readout", "cause"]).auroc.agg(["mean", "std", "count"]).reset_index()
    T.to_csv(out / "tables" / "T4d_uncertainty_selectivity_long.csv", index=False)
    T.pivot_table(index=["system", "readout"], columns="cause", values="mean")[
        [c for c in CAUSES if c in set(T.cause)]].round(3).to_csv(out / "tables" / "T4d_uncertainty_selectivity.csv")
    _fig_selectivity(T, out)
    return T


def _fig_selectivity(T: pd.DataFrame, out: Path) -> None:
    g = T[T.system == "V4"]
    if g.empty:
        return
    order = [r for r in ("sensor flag (1 - min r)", "sensor uncertainty (u_sensor)", "intent ambiguity (dissonance)",
                         "sensor conflict", "vacuity (u)", "1 - max p") if r in set(g.readout)]
    cols = [c for c in CAUSES if c in set(g.cause)]
    M = g.pivot_table(index="readout", columns="cause", values="mean").reindex(index=order, columns=cols).to_numpy()
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(order) + 1.3))
    im = ax.imshow(M, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[i, j] - 0.5) > 0.32 else INK)
    ax.set_xticks(range(len(cols)), [c.replace(" (", "\n(") for c in cols], fontsize=6.5)
    ax.set_yticks(range(len(order)), order, fontsize=6.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("AUROC vs clean windows\n(0.5 = no response)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_title(f"Which readout of {LABEL['V4']} responds to which cause", loc="left")
    save_fig(fig, out, "F14_uncertainty_selectivity")


# ============================================================================
# C5 — fallback and unexpected-loss penalty
# ============================================================================
def c5_fallback(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    """Sensor loss at test time vs a model trained without that sensor (the gap = learned dependence).

    One sensor lost (S1-S3) is compared with the clean-trained pair model, two sensors lost (S4-S6) with the
    clean-trained single-sensor model. Penalty > 0: the fused model does worse than if it had never expected
    the lost sensor(s).
    """
    models = [m for m in PRIMARY + ABLATIONS + ["Concat3_Clean"] if R.has(m)]
    refs = {"ET": ("EEG_EMG_Clean", "S3"), "EMG": ("EEG_ET_Clean", "S2"), "EEG": ("EMG_ET_Clean", "S1")}
    ref_of = {sc: COALITION_MODEL[keep] for sc, keep in REMOVAL_KEEP.items() if sc != "S0"}
    rows, long_rows = [], []
    for mdl in models:
        r = {"model": mdl, "label": LABEL.get(mdl, mdl)}
        for sc in ("S1", "S2", "S3", "S4", "S5", "S6"):
            r[sc] = R.subj(mdl, f"main_{sc}_task6_balanced_accuracy").mean() * 100
            ref = ref_of[sc]
            if R.has(ref):
                pr = paired(R.subj(ref, "task6_balanced_accuracy") * 100, R.subj(mdl, f"main_{sc}_task6_balanced_accuracy") * 100)
                long_rows.append({"model": mdl, "scenario": sc, "lost": REMOVAL_NAME[sc], "reference": ref,
                                  "reference_bacc": R.subj(ref, "task6_balanced_accuracy").mean() * 100,
                                  "model_bacc_after_loss": r[sc], "penalty": pr["delta"], "ci_lo": pr["ci_lo"],
                                  "ci_hi": pr["ci_hi"], "p": pr["p"], "subjects_worse_than_reference": pr["wins"]})
        for mod, (ref, sc) in refs.items():
            if R.has(ref):
                pen = (R.subj(ref, "task6_balanced_accuracy") - R.subj(mdl, f"main_{sc}_task6_balanced_accuracy")) * 100
                r[f"penalty_{mod}"] = pen.mean()
                r[f"penalty_{mod}_sd"] = pen.std(ddof=1)
        rows.append(r)
    T5 = pd.DataFrame(rows)
    for mod, (ref, _) in refs.items():
        if R.has(ref):
            T5.loc[len(T5)] = {"model": ref, "label": f"{ref} (trained without {mod})",
                               **{f"S0_ref_{mod}": R.subj(ref, "task6_balanced_accuracy").mean() * 100}}
    T5.to_csv(out / "tables" / "T5_fallback.csv", index=False)
    if long_rows:
        T5b = pd.DataFrame(long_rows)
        T5b["p_holm"] = holm_by(T5b, "p", ["model"])
        T5b.to_csv(out / "tables" / "T5b_learned_dependence.csv", index=False)
    if R.has("V4") and R.has("EEG_EMG_Clean"):
        v4s3 = R.subj("V4", "main_S3_task6_balanced_accuracy").mean() * 100
        ref = R.subj("EEG_EMG_Clean", "task6_balanced_accuracy").mean() * 100
        pen = float(T5.loc[T5.model == "V4", "penalty_ET"].iloc[0])
        V["SC6"] = (bool(v4s3 >= ref - 2.0 and pen <= 2.0),
                    f"V4 without gaze {v4s3:.2f} vs EEG+EMG model {ref:.2f}; unexpected ET-loss penalty {pen:.2f} pp")
    _fig_fallback(R, out)
    return T5


def _fig_fallback(R: Results, out: Path) -> None:
    """Accuracy when one sensor is lost, against a model trained without that sensor (black tick)."""
    plt = _mpl()
    best_ct = R.best_ct()
    show = [m for m in ("V4", "TMC_CT") if R.has(m)] + ([best_ct] if best_ct else [])
    if not show:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    first = True
    for ax, scs, title in ((axes[0], ("S1", "S2", "S3"), "One sensor lost"), (axes[1], ("S4", "S5", "S6"), "Two sensors lost")):
        w = 0.8 / len(show)
        for i, m in enumerate(show):
            vals = [R.subj(m, f"main_{sc}_task6_balanced_accuracy").mean() * 100 for sc in scs]
            lab = LABEL.get(m, m) + (" (best corruption-trained baseline)" if m == best_ct else "")
            ax.bar(np.arange(3) + i * w - 0.4 + w / 2, vals, width=w * 0.9, label=lab if ax is axes[0] else None,
                   color=BEST_CT_COLOR if m == best_ct else MODEL_COLOR.get(m, "#9b9a93"))
        for gi, sc in enumerate(scs):
            ref = COALITION_MODEL[REMOVAL_KEEP[sc]]
            if R.has(ref):
                v = R.subj(ref, "task6_balanced_accuracy").mean() * 100
                ax.plot([gi - 0.42, gi + 0.42], [v, v], color=INK, lw=1.4,
                        label="model trained without the lost sensor(s)" if first else None)
                first = False
        ax.axhline(100 * CHANCE6, color=MUTED, lw=0.6)
        ax.set_xticks(range(3), [REMOVAL_NAME[sc] for sc in scs])
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Six-class balanced accuracy (%)")
    h, l = [], []
    for ax in axes:
        hh, ll = ax.get_legend_handles_labels()
        h, l = h + hh, l + ll
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    save_fig(fig, out, "F7_fallback")


# ============================================================================
# C7 — evolving intent (time course, accumulation, pre-cue)
# ============================================================================
LAMBDA_SWEEP = (0.0, 0.25, 0.5, 0.75, 0.9)        # 0 = single window; 0.5 = pre-declared


def _alpha_probs(logits):
    a = np.exp(np.clip(logits, -50, 50))
    return a / a.sum(1, keepdims=True)


def c7_evolving(R: Results, out: Path, V: Dict, lam: float = 0.5) -> pd.DataFrame:
    if not R.has("V4") or R.trial_timing is None or R.extra_manifest is None or R.main_manifest is None:
        return pd.DataFrame()
    tt = R.trial_timing.set_index("trial_key")
    mm = R.main_manifest.set_index("window_id")
    em = R.extra_manifest.set_index("window_id")
    bins = np.arange(-2.0, 5.01, 0.25)
    curve_rows, ttd_rows, pre_rows, which_rows = [], [], [], []
    for _, ft in R.fits("V4").iterrows():
        f, s, subj = int(ft.fold_id), int(ft.seed), int(ft.subject)
        lg, dg = R.npz("V4", f, s, "logits"), R.npz("V4", f, s, "diag")
        if lg is None or dg is None or "main__S0__uni_task" not in dg or "extra__S0__uni_task" not in dg:
            continue
        parts = []
        for set_name, man in (("main", mm), ("extra", em)):
            wid = lg[f"{set_name}__window_id"]
            meta = man.reindex(wid)
            d = pd.DataFrame({"window_id": wid, "trial_key": meta["trial_key"].to_numpy(),
                              "end_s": meta["end_s"].to_numpy(), "y_task": lg[f"{set_name}__y_task"]})
            P = _alpha_probs(lg[f"{set_name}__S0__task"])
            U = dg[f"{set_name}__S0__uni_task"]
            J = dg[f"{set_name}__S0__joint_task"]
            for k in range(6):
                d[f"p{k}"] = P[:, k]
            d["E"] = list(np.exp(np.clip(lg[f"{set_name}__S0__task"], -50, 50)) - 1.0)
            for mi, mname in enumerate(C.MODALITIES):
                d[f"P_{mname}"] = list(_alpha_probs(np.log(np.exp(np.clip(U[:, mi, :], -10, 10)) + 1.0)))
            d["P_joint"] = list(_alpha_probs(np.log(np.exp(np.clip(J, -10, 10)) + 1.0)))
            d["diss6"] = dg[f"{set_name}__S0__diss6"]
            d["diss5"] = dg[f"{set_name}__S0__diss5"]
            d["u_full"] = dg[f"{set_name}__S0__u_full"]
            r = dg[f"{set_name}__S0__r"]
            for mi, mname in enumerate(C.MODALITIES):
                d[f"r_{mname}"] = r[:, mi]
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        d = d.join(tt[["trial_task", "onset_s"]], on="trial_key")
        d = d[d.trial_task.notna()]
        d["rel"] = d["end_s"] - d["onset_s"]
        act = d[d.trial_task > 0].copy()
        act["task"] = act.trial_task.astype(int)
        act["p_true"] = act.apply(lambda r: r[f"p{int(r.task)}"], axis=1)
        for src in ("EEG", "EMG", "ET", "joint"):
            col = f"P_{src}"
            act[f"p_true_{src}"] = [p[int(t)] for p, t in zip(act[col], act.task)]
        act["bin"] = pd.cut(act.rel, bins)
        g = act.groupby("bin", observed=True)
        cur = g[["p_true", "p_true_EEG", "p_true_EMG", "p_true_ET", "p_true_joint", "diss6", "u_full",
                 "r_EEG", "r_EMG", "r_ET"]].mean()
        cur["subject"] = subj
        cur["t"] = [b.mid for b in cur.index]
        curve_rows.append(cur.reset_index(drop=True))
        # time to a stable correct decision after onset: single window vs evidence accumulation
        for tk, tr in act.sort_values("end_s").groupby("trial_key"):
            tr = tr[tr.rel >= 0]
            if len(tr) < 3:
                continue
            truth = int(tr.task.iloc[0])
            pred_single = np.array([np.argmax([r[f"p{k}"] for k in range(6)]) for _, r in tr.iterrows()])
            rel = tr.rel.to_numpy()

            def first_stable(pred):
                ok = pred == truth
                for i in range(len(ok) - 2):
                    if ok[i] and ok[i + 1] and ok[i + 2]:
                        return rel[i]
                return np.nan

            def accumulate(lam_):
                Eacc, pred = None, []
                for e in tr.E:
                    Eacc = np.asarray(e) if Eacc is None else lam_ * Eacc + np.asarray(e)
                    pred.append(int(np.argmax(Eacc)))
                return np.array(pred)
            row_t = {"subject": subj, "trial_key": tk, "ttd_single": first_stable(pred_single),
                     "ttd_accumulated": first_stable(accumulate(lam))}
            for lam_ in LAMBDA_SWEEP:                     # sensitivity of the (pre-declared) lambda = 0.5
                row_t[f"ttd_lambda_{lam_:.2f}"] = first_stable(accumulate(lam_))
            ttd_rows.append(row_t)
        # pre-cue: REST windows inside action trials, decided by each source's best non-REST class
        pre = d[(d.y_task == 0) & (d.trial_task > 0) & (d.rel < -0.25)]
        for src in ("fused", "EEG", "EMG", "ET", "joint"):
            if src == "fused":
                pred = pre[[f"p{k}" for k in range(1, 6)]].to_numpy().argmax(1) + 1
            else:
                pred = np.array([np.argmax(p[1:]) + 1 for p in pre[f"P_{src}"]])
            hit = pd.Series(pred == pre.trial_task.to_numpy(), index=pre.trial_key.to_numpy())
            per_trial = hit.groupby(level=0).mean() > 0.5
            pre_rows.append({"subject": subj, "source": src, "window_acc": float(hit.mean()),
                             "trial_acc": float(per_trial.mean()), "n_trials": int(per_trial.size)})
        # ET channel-group check (drift confound): pre-cue windows under ET_KEEP_* scenarios, ET head only
        main_pre = np.isin(lg["main__window_id"], pre.window_id.to_numpy())
        for gname in C.ET_GROUPS:
            key = f"main__ET_KEEP_{gname}__uni_task"
            if key in dg and main_pre.any():
                U = dg[key][main_pre, 2, :]
                truth = mm.reindex(lg["main__window_id"][main_pre]).trial_task.to_numpy()
                tks = mm.reindex(lg["main__window_id"][main_pre]).trial_key.to_numpy()
                hit = pd.Series(U[:, 1:].argmax(1) + 1 == truth, index=tks)
                pre_rows.append({"subject": subj, "source": f"ET_only_{gname}", "window_acc": float(hit.mean()),
                                 "trial_acc": float((hit.groupby(level=0).mean() > 0.5).mean()),
                                 "n_trials": int(hit.index.nunique())})
        # which-action uncertainty: REST-only trials vs pre-cue rest of action trials
        rest_only = d[(d.trial_task == 0)]
        which_rows.append({"subject": subj, "diss5_rest_only": rest_only.diss5.mean(), "diss5_precue": pre.diss5.mean()})
    if not curve_rows:
        return pd.DataFrame()
    CUR = pd.concat(curve_rows).groupby(["subject", "t"]).mean().reset_index()
    CURm = CUR.groupby("t").mean(numeric_only=True).drop(columns="subject")
    CURm.to_csv(out / "tables" / "T8_evolving_intent_curves.csv")
    TTD = pd.DataFrame(ttd_rows).groupby("subject")[["ttd_single", "ttd_accumulated"]].median()
    PRE = pd.DataFrame(pre_rows).groupby(["subject", "source"]).mean().reset_index()
    WHICH = pd.DataFrame(which_rows).groupby("subject").mean()
    summ = {"ttd_single_median_s": TTD.ttd_single.mean(), "ttd_accumulated_median_s": TTD.ttd_accumulated.mean(),
            "ttd_wilcoxon_p": paired(TTD.ttd_single, TTD.ttd_accumulated)["p"],
            "diss5_rest_only": WHICH.diss5_rest_only.mean(), "diss5_precue": WHICH.diss5_precue.mean(),
            "diss5_p": paired(WHICH.diss5_rest_only, WHICH.diss5_precue)["p"]}
    pd.DataFrame([summ]).to_csv(out / "tables" / "T8_evolving_intent.csv", index=False)
    TTDall = pd.DataFrame(ttd_rows)
    lam_rows = []
    for lam_ in LAMBDA_SWEEP:
        c = f"ttd_lambda_{lam_:.2f}"
        per_s = TTDall.groupby("subject")[c].median()
        reached = TTDall.groupby("subject")[c].apply(lambda x: x.notna().mean())
        lam_rows.append({"lambda": lam_, "ttd_median_s_mean_over_subjects": per_s.mean(),
                         "trials_reaching_stable_correct": reached.mean(), "pre_declared": bool(abs(lam_ - lam) < 1e-9)})
    pd.DataFrame(lam_rows).to_csv(out / "tables" / "T8g_accumulation_lambda.csv", index=False)
    PRE.to_csv(out / "tables" / "T8b_precue_by_subject.csv", index=False)

    def wilson_lo(k, n, z=1.96):
        if n == 0:
            return np.nan
        p = k / n
        return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    PRE["above_chance"] = [wilson_lo(round(a * n), n) > 0.2 for a, n in zip(PRE.trial_acc, PRE.n_trials)]
    pre_summary = PRE.groupby("source").agg(trial_acc=("trial_acc", "mean"), window_acc=("window_acc", "mean"),
                                            subjects_above_chance=("above_chance", "sum"),
                                            n_subjects=("subject", "nunique"))
    pre_summary.to_csv(out / "tables" / "T8c_precue_summary.csv")
    acc_ok = summ["ttd_accumulated_median_s"] <= summ["ttd_single_median_s"]
    et_ok = pre_summary.loc["ET", "subjects_above_chance"] >= 18 if "ET" in pre_summary.index else False
    gz_ok = (pre_summary.loc["ET_only_GAZE2D", "subjects_above_chance"] > 0.5 * pre_summary.loc["ET_only_GAZE2D", "n_subjects"]
             if "ET_only_GAZE2D" in pre_summary.index else False)
    V["SC7"] = (bool(acc_ok and et_ok and gz_ok),
                f"time to stable correct decision: accumulated {summ['ttd_accumulated_median_s']:.2f}s vs single "
                f"{summ['ttd_single_median_s']:.2f}s; ET head pre-cue above chance in "
                f"{pre_summary.loc['ET', 'subjects_above_chance'] if 'ET' in pre_summary.index else 'NA'} subjects; "
                f"2-D gaze only above chance in "
                f"{pre_summary.loc['ET_only_GAZE2D', 'subjects_above_chance'] if 'ET_only_GAZE2D' in pre_summary.index else 'NA'}")
    _fig_timecourse(CURm, out)
    _fig_precue(pre_summary, out)
    return CURm


def _fig_timecourse(CURm: pd.DataFrame, out: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharex=True)
    t = CURm.index.to_numpy()
    ax = axes[0]
    ax.plot(t, CURm.p_true, color=INK, label="fused belief", lw=1.8)
    for src in ("EEG", "EMG", "ET"):
        ax.plot(t, CURm[f"p_true_{src}"], color=MOD_COLOR[src], label=f"{src} evidence")
    ax.plot(t, CURm.p_true_joint, color=MUTED, label="joint source")
    ax.set_ylabel("P(cued task)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Belief in the cued task", loc="left")
    ax.legend(loc="upper left", fontsize=6.5)
    ax = axes[1]
    for col, c, lab in (("diss6", SLOT[4], "ambiguity"), ("u_full", SLOT[3], "vacuity")):
        ax.plot(t, CURm[col], color=c)
        ax.annotate(lab, (t[-1], CURm[col].iloc[-1]), xytext=(3, 0), textcoords="offset points", fontsize=6.5,
                    color=INK2, va="center")
    ax.set_ylim(0, 1.02)
    ax.set_title("Intent uncertainty", loc="left")
    ax = axes[2]
    for src in ("EEG", "EMG", "ET"):
        ax.plot(t, CURm[f"r_{src}"], color=MOD_COLOR[src], label=src)   # lines sit near 1: legend, not direct labels
    ax.set_ylim(0, 1.05)
    ax.set_title("Sensor reliability r", loc="left")
    ax.legend(loc="lower right", fontsize=6.5)
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("Time from onset (s)")
    fig.tight_layout()
    save_fig(fig, out, "F9_evolving_intent")


def _fig_precue(PS: pd.DataFrame, out: Path) -> None:
    if PS.empty:
        return
    plt = _mpl()
    order = [s for s in ("fused", "joint", "EEG", "EMG", "ET", "ET_only_GAZE2D", "ET_only_HEADIMU", "ET_only_PUPIL",
                         "ET_only_EYE3D") if s in PS.index]
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    vals = PS.loc[order, "trial_acc"] * 100
    cols = [MOD_COLOR.get(s, MOD_COLOR["ET"] if s.startswith("ET_only") else INK) for s in order]
    ax.bar(range(len(order)), vals, color=cols, width=0.65)
    for i, (v, n, k) in enumerate(zip(vals, PS.loc[order, "n_subjects"], PS.loc[order, "subjects_above_chance"])):
        ax.text(i, v + 1, f"{int(k)}/{int(n)}", ha="center", fontsize=6.5, color=INK2)
    ax.axhline(20, color=MUTED, lw=0.8)
    ax.text(1.01, 20, "chance\n(20 %)", transform=ax.get_yaxis_transform(), fontsize=6.5, color=INK2, ha="left",
            va="center", clip_on=False)                     # outside the plot: every bar sits near the line
    names = {"fused": "fused", "joint": "joint", "EEG": "EEG", "EMG": "EMG", "ET": "ET", "ET_only_GAZE2D": "ET: 2-D gaze",
             "ET_only_HEADIMU": "ET: head motion", "ET_only_PUPIL": "ET: pupil", "ET_only_EYE3D": "ET: 3-D eye"}
    ax.set_xticks(range(len(order)), [names.get(s, s) for s in order], rotation=30, ha="right")
    ax.set_ylabel("Trials with the upcoming\ntask decoded (%)")
    ax.set_title("Upcoming task from pre-cue rest windows\n(labels: participants above chance)", loc="left")
    save_fig(fig, out, "F9b_precue")


def c7b_temporal(R: Results, out: Path) -> pd.DataFrame:
    """Evolving intent for EVERY model on identical windows (RQ2).

    tracking   transition windows: Spearman / MAE between p(action) and the true action share; Brier score of
               the six-class belief against the mixture target (1 - a) REST + a cued task
    onset      whole action trials replayed in time order (kept + skipped windows): first time after onset with
               p(action) > 0.5 in two consecutive windows; false-action rate in windows that end > 0.5 s before onset
    stability  class flips between consecutive pure windows of the same trial and label (clean, 75 % gaze invalid)
    """
    if R.trial_timing is None or R.extra_manifest is None or R.main_manifest is None:
        return pd.DataFrame()
    tt = R.trial_timing.set_index("trial_key")
    mm = R.main_manifest.set_index("window_id")
    em = R.extra_manifest.set_index("window_id")
    rows = []
    for mdl in [m for m in PRIMARY + ABLATIONS if R.has(m)]:
        for _, ft in R.fits(mdl).iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            lg = R.npz(mdl, f, s, "logits")
            if lg is None or "extra__window_id" not in lg or "extra__S0__action" not in lg:
                continue
            row = {"model": mdl, "subject": int(ft.subject)}
            ex = em.reindex(lg["extra__window_id"])
            tr = ex["kind"].to_numpy() == "transition"
            if tr.any():
                pa = softmax(lg["extra__S0__action"])[tr, 1]
                a = ex["action_frac"].to_numpy(float)[tr]
                k = ex["trial_task"].to_numpy()[tr].astype(int)
                row["spearman_paction_vs_share"] = spearman(pa, a)
                row["mae_paction_vs_share"] = float(np.mean(np.abs(pa - a)))
                t = np.zeros((int(tr.sum()), 6))
                t[:, 0] = 1.0 - a
                t[np.arange(len(k)), k] += a
                row["soft_brier_transitions"] = brier(softmax(lg["extra__S0__task"])[tr], t)
            parts = []
            for set_name, man in (("main", mm), ("extra", em)):
                meta = man.reindex(lg[f"{set_name}__window_id"])
                parts.append(pd.DataFrame({"trial_key": meta["trial_key"].to_numpy(), "end_s": meta["end_s"].to_numpy(),
                                           "p_action": softmax(lg[f"{set_name}__S0__action"])[:, 1]}))
            d = pd.concat(parts, ignore_index=True).join(tt[["trial_task", "onset_s"]], on="trial_key")
            d = d[(d.trial_task > 0) & d.onset_s.notna()]
            d["rel"] = d.end_s - d.onset_s
            delays, detected, fa = [], [], []
            for _, g in d.sort_values("end_s").groupby("trial_key"):
                pre = g[g.rel < -0.5]
                if len(pre):
                    fa.append(float((pre.p_action > 0.5).mean()))
                post = g[g.rel >= 0]
                if len(post) < 2:
                    continue
                hit = post.p_action.to_numpy() > 0.5
                both = hit[:-1] & hit[1:]
                detected.append(float(both.any()))
                if both.any():
                    delays.append(float(post.rel.to_numpy()[np.argmax(both)]))
            row["onset_detection_delay_s"] = float(np.median(delays)) if delays else np.nan
            row["onset_detection_rate"] = float(np.mean(detected)) if detected else np.nan
            row["false_action_rate_before_onset"] = float(np.mean(fa)) if fa else np.nan
            meta = mm.reindex(lg["main__window_id"])
            for sc in ("S0", "ET_INVALID75"):
                kk = f"main__{sc}__task"
                if kk not in lg:
                    continue
                dd = pd.DataFrame({"trial_key": meta.trial_key.to_numpy(), "end_s": meta.end_s.to_numpy(),
                                   "y": lg["main__y_task"], "pred": lg[kk].argmax(1)}).sort_values(["trial_key", "end_s"])
                tk_, y_, p_ = dd.trial_key.to_numpy(), dd.y.to_numpy(), dd.pred.to_numpy()
                same = (tk_[1:] == tk_[:-1]) & (y_[1:] == y_[:-1])
                row[f"flip_rate_{sc}"] = float((p_[1:] != p_[:-1])[same].mean()) if same.any() else np.nan
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    P = pd.DataFrame(rows).groupby(["model", "subject"]).mean(numeric_only=True)
    PER_SUBJECT["temporal"] = P
    mets = [c for c in P.columns]
    T = P.groupby("model").mean()
    for m in mets:
        T[m + "_ci_lo"] = P.groupby("model")[m].apply(lambda x: boot_ci(x)[0])
        T[m + "_ci_hi"] = P.groupby("model")[m].apply(lambda x: boot_ci(x)[1])
    T.to_csv(out / "tables" / "T8d_temporal_all_models.csv")
    if "V4" in P.index.get_level_values(0):
        tr_ = []
        for m in mets:
            for other in [x for x in P.index.get_level_values(0).unique() if x != "V4"]:
                tr_.append({"metric": m, "comparator": other, **paired(P.loc["V4"][m], P.loc[other][m])})
        TT = pd.DataFrame(tr_)
        TT["p_holm"] = holm_by(TT, "p", ["metric"])
        TT.to_csv(out / "tables" / "T8e_temporal_tests.csv", index=False)
    return T


REPLAY_SC = "ET_INVALID50"          # evaluated on both the kept and the skipped (transition) windows


def c7c_replay_degraded(R: Results, out: Path) -> pd.DataFrame:
    """The 2x2 in time: whole action trials replayed with clean sensors and with half of the gaze samples invalid.

    Expected if the outputs are separated: under gaze loss r_ET and u_sensor rise for the whole trial while the
    intent ambiguity still peaks around movement onset, and the belief in the cued task still rises.
    """
    if R.trial_timing is None or R.extra_manifest is None or R.main_manifest is None or not R.has("V4"):
        return pd.DataFrame()
    tt = R.trial_timing.set_index("trial_key")
    mans = {"main": R.main_manifest.set_index("window_id"), "extra": R.extra_manifest.set_index("window_id")}
    bins = np.arange(-2.0, 5.01, 0.25)
    best = R.best_ct()
    rows = []
    for mdl in [m for m in ("V4", best) if m and R.has(m)]:
        for _, ft in R.fits(mdl).iterrows():
            f, s = int(ft.fold_id), int(ft.seed)
            lg, dg = R.npz(mdl, f, s, "logits"), (R.npz(mdl, f, s, "diag") or {})
            if lg is None:
                continue
            for sc in ("S0", REPLAY_SC):
                parts = []
                for set_name, man in mans.items():
                    k = f"{set_name}__{sc}__task"
                    if k not in lg:
                        continue
                    meta = man.reindex(lg[f"{set_name}__window_id"])
                    d = pd.DataFrame({"trial_key": meta["trial_key"].to_numpy(), "end_s": meta["end_s"].to_numpy()})
                    P = softmax(lg[k])
                    for c in range(6):
                        d[f"p{c}"] = P[:, c]
                    kd = f"{set_name}__{sc}__"
                    if kd + "r" in dg:
                        for j, m in enumerate(C.MODALITIES):
                            d[f"r_{m}"] = dg[kd + "r"][:, j]
                        for key in ("u_sensor", "diss6"):
                            if kd + key in dg:
                                d[key] = dg[kd + key]
                    parts.append(d)
                if not parts:
                    continue
                d = pd.concat(parts, ignore_index=True).join(tt[["trial_task", "onset_s"]], on="trial_key")
                d = d[(d.trial_task > 0) & d.onset_s.notna()].copy()
                d["p_cued"] = d[[f"p{c}" for c in range(6)]].to_numpy()[np.arange(len(d)), d.trial_task.astype(int).to_numpy()]
                d["bin"] = pd.cut(d.end_s - d.onset_s, bins)
                cols = [c for c in ("p_cued", "r_EEG", "r_EMG", "r_ET", "u_sensor", "diss6") if c in d]
                g = d.groupby("bin", observed=True)[cols].mean()
                g["t"] = [b.mid for b in g.index]
                g["model"], g["scenario"], g["subject"] = mdl, sc, int(ft.subject)
                rows.append(g.reset_index(drop=True))
    if not rows:
        return pd.DataFrame()
    CUR = pd.concat(rows).groupby(["model", "scenario", "subject", "t"]).mean(numeric_only=True).reset_index()
    T = CUR.groupby(["model", "scenario", "t"]).mean(numeric_only=True).drop(columns="subject").reset_index()
    T.to_csv(out / "tables" / "T8f_replay_clean_vs_gaze_loss.csv", index=False)
    _fig_replay(T, best, out)
    return T


def _fig_replay(T: pd.DataFrame, best: Optional[str], out: Path) -> None:
    v = T[T.model == "V4"]
    if v.empty:
        return
    plt = _mpl()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharex=True)
    ls = {"S0": "-", REPLAY_SC: "--"}
    for sc in ("S0", REPLAY_SC):
        g = v[v.scenario == sc]
        axes[0].plot(g.t, g.p_cued, ls=ls[sc], color=MODEL_COLOR["V4"], lw=1.6)
        if best:
            b = T[(T.model == best) & (T.scenario == sc)]
            axes[0].plot(b.t, b.p_cued, ls=ls[sc], color=BEST_CT_COLOR, lw=1.1)
        for m in C.MODALITIES:
            if f"r_{m}" in g:
                axes[1].plot(g.t, g[f"r_{m}"], ls=ls[sc], color=MOD_COLOR[m])
        for col, c in (("u_sensor", SLOT[3]), ("diss6", SLOT[4])):
            if col in g:
                axes[2].plot(g.t, g[col], ls=ls[sc], color=c)
    axes[0].set_ylabel("P(cued task)")
    axes[0].set_title("Belief in the cued task", loc="left")
    axes[1].set_title("Sensor reliability r", loc="left")
    axes[2].set_title("Sensor vs intent uncertainty", loc="left")
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("Time from onset (s)")
        ax.set_ylim(0, 1.05)
    h0 = [Line2D([], [], color=MODEL_COLOR["V4"], lw=1.6)] + ([Line2D([], [], color=BEST_CT_COLOR)] if best else [])
    box = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)   # legends sit on the onset line
    axes[0].legend(h0, [LABEL["V4"]] + ([LABEL.get(best, best)] if best else []), loc="upper left", fontsize=6, **box)
    axes[1].legend([Line2D([], [], color=MOD_COLOR[m]) for m in C.MODALITIES], list(C.MODALITIES), loc="lower left", fontsize=6,
                   **box)
    axes[2].legend([Line2D([], [], color=SLOT[3]), Line2D([], [], color=SLOT[4])], ["sensor (u_sensor)", "intent (dissonance)"],
                   loc="upper left", fontsize=6, **box)
    fig.legend([Line2D([], [], color=INK, ls="-"), Line2D([], [], color=INK, ls="--")],
               ["clean sensors", "50 % of gaze samples invalid"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
               fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_fig(fig, out, "F15_replay_clean_vs_gaze_loss")


# ============================================================================
# C8 — calibration and selective prediction under degradation
# ============================================================================
def _fit_T(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits.astype(np.float64)

    def nll(t):
        p = softmax(z / t)
        return -np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


CAL_SC = ("S0", "ET_INVALID75", "MIXED_MODERATE", "EMG_ATTEN25", "ET_GAZEOFF2")
RC_GRID = np.linspace(0.05, 1.0, 20)


def c8_calibration(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    """LOSO temperature (fitted on the other subjects' clean predictions, then frozen for every degraded test).

    ECE / NLL / Brier use the temperature-scaled belief; selective prediction (coverage at 5 % risk, AURC,
    risk-coverage curves) ranks windows by the model's own confidence. Transition windows: Brier score of the
    belief against the mixture target.
    """
    em = R.extra_manifest.set_index("window_id") if R.extra_manifest is not None else None
    rows, curves, rel_bins = [], [], {}
    nb = 10
    for mdl in [m for m in PRIMARY if R.has(m)]:
        cache = {}
        for _, ft in R.fits(mdl).iterrows():
            lg = R.npz(mdl, int(ft.fold_id), int(ft.seed), "logits")
            if lg is not None:
                keep = ["main__y_task"] + [f"main__{sc}__task" for sc in CAL_SC] + ["extra__window_id", "extra__S0__task"]
                cache[(int(ft.subject), int(ft.seed))] = {k: lg[k] for k in keep if k in lg}
        for (subj, seed), lg in cache.items():
            others = [(s2, sd2) for (s2, sd2) in cache if s2 != subj and sd2 == seed]
            if not others:
                continue
            Zo = np.concatenate([cache[o]["main__S0__task"] for o in others])
            Yo = np.concatenate([cache[o]["main__y_task"] for o in others]).astype(int)
            T = _fit_T(Zo, Yo)
            y = lg["main__y_task"].astype(int)
            oh = np.eye(6)[y]
            r = {"model": mdl, "subject": subj, "seed": seed, "T": T}
            for sc in CAL_SC:
                k = f"main__{sc}__task"
                if k not in lg:
                    continue
                p = softmax(lg[k] / T)
                p_raw = softmax(lg[k])
                wrong = p_raw.argmax(1) != y                      # does uncertainty flag the model's own errors?
                r[f"err_auroc_{sc}"] = auroc(1 - p_raw.max(1)[wrong], 1 - p_raw.max(1)[~wrong])
                r[f"ece_{sc}"] = ece(p, y) * 100
                r[f"nll_{sc}"] = float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean())
                r[f"brier_{sc}"] = brier(p, oh)
                r[f"cov5_{sc}"] = coverage_at_risk(p_raw, y) * 100
                rc, r[f"aurc_{sc}"] = risk_coverage(p_raw, y, RC_GRID)
                if sc in ("S0", "ET_INVALID75"):
                    curves.append({"model": mdl, "subject": subj, "scenario": sc, **{f"c{c:.2f}": v * 100 for c, v in zip(RC_GRID, rc)}})
                    conf, hit = p.max(1), (p.argmax(1) == y)
                    b = np.minimum((conf * nb).astype(int), nb - 1)
                    acc_ = rel_bins.setdefault((mdl, sc), np.zeros((nb, 3)))
                    np.add.at(acc_, b, np.c_[conf, hit, np.ones_like(conf)])
            if em is not None and "extra__window_id" in lg:
                ex = em.reindex(lg["extra__window_id"])
                tr = ex["kind"].to_numpy() == "transition"
                if tr.any():
                    a = ex["action_frac"].to_numpy(float)[tr]
                    kk = ex["trial_task"].to_numpy()[tr].astype(int)
                    t = np.zeros((int(tr.sum()), 6))
                    t[:, 0] = 1.0 - a
                    t[np.arange(len(kk)), kk] += a
                    r["soft_brier_transitions"] = brier(softmax(lg["extra__S0__task"][tr] / T), t)
            rows.append(r)
    if not rows:
        return pd.DataFrame()
    L = pd.DataFrame(rows).groupby(["model", "subject"]).mean(numeric_only=True).reset_index()
    if "ece_ET_INVALID75" in L:
        L["ece_drift_inv75"] = L["ece_ET_INVALID75"] - L["ece_S0"]
    T7 = L.groupby("model").mean(numeric_only=True).drop(columns=["subject", "seed"], errors="ignore")
    T7.to_csv(out / "tables" / "T7_calibration.csv")
    if "V4" in set(L.model):
        Li = L.set_index(["model", "subject"])
        tr_ = []
        for met in [c for c in ("ece_drift_inv75", "ece_S0", "ece_ET_INVALID75", "brier_ET_INVALID75", "aurc_S0",
                                "aurc_ET_INVALID75", "soft_brier_transitions") if c in Li]:
            for other in [m for m in L.model.unique() if m != "V4"]:
                tr_.append({"metric": met, "comparator": other, **paired(Li.loc["V4"][met], Li.loc[other][met])})
        if tr_:
            TT = pd.DataFrame(tr_)
            TT["p_holm"] = holm_by(TT, "p", ["metric"])
            TT.to_csv(out / "tables" / "T7b_calibration_tests.csv", index=False)
    if "V4" in T7.index and "ece_drift_inv75" in T7:
        ct = T7.loc[[m for m in CT_BASELINES + ["TMC_CT"] if m in T7.index], "ece_drift_inv75"]
        if len(ct):
            V["SC8"] = (bool(T7.loc["V4", "ece_drift_inv75"] <= ct.min()),
                        f"ECE drift clean->ET 75% invalid: V4 {T7.loc['V4', 'ece_drift_inv75']:.2f} pp vs best "
                        f"corruption-trained baseline {ct.min():.2f} pp ({ct.idxmin()})")
    CV = pd.DataFrame(curves)
    if len(CV):
        CV.groupby(["model", "scenario"]).mean(numeric_only=True).drop(columns="subject").to_csv(
            out / "tables" / "T7c_risk_coverage_curves.csv")
    _fig_risk(R, CV, rel_bins, out)
    return T7


def _fig_risk(R: Results, CV: pd.DataFrame, rel_bins: Dict, out: Path) -> None:
    if CV.empty:
        return
    plt = _mpl()
    best = R.best_ct()
    show = [m for m in ("V4", "TMC_CT", best) if m and m in set(CV.model)]
    colors = {m: (BEST_CT_COLOR if m == best else MODEL_COLOR.get(m, MUTED)) for m in show}
    labels = {m: LABEL.get(m, m) + (" (best corruption-trained)" if m == best else "") for m in show}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    cov = RC_GRID * 100
    ccols = [f"c{c:.2f}" for c in RC_GRID]
    for ax, sc, title in ((axes[0], "S0", "clean"), (axes[1], "ET_INVALID75", "75 % gaze invalid")):
        for m in show:
            g = CV[(CV.model == m) & (CV.scenario == sc)]
            if len(g):
                ax.plot(cov, g[ccols].mean().to_numpy(), color=colors[m], lw=1.6 if m == "V4" else 1.1, label=labels[m])
        ax.set_xlabel("Coverage (% of windows decided)")
        ax.set_title(f"Risk, {title}", loc="left")
        ax.set_xlim(0, 100)
    axes[0].set_ylabel("Error among decided windows (%)")
    lo_, hi_ = min(a.get_ylim()[0] for a in axes[:2]), max(a.get_ylim()[1] for a in axes[:2])
    for a in axes[:2]:                                     # same scale: clean and degraded compare directly
        a.set_ylim(lo_, hi_)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
    for m in show:
        acc_ = rel_bins.get((m, "ET_INVALID75"))
        if acc_ is None:
            continue
        ok = acc_[:, 2] > 0
        ax.plot(acc_[ok, 0] / acc_[ok, 2], acc_[ok, 1] / acc_[ok, 2], "-o", ms=3, color=colors[m])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence (temperature-scaled)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Calibration, 75 % gaze invalid", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    save_fig(fig, out, "F10_risk_coverage")


# ============================================================================
# C3b — post-freeze subjects (descriptive, n = 3) and C9 latency
# ============================================================================
# Unseen participants: one acquisition rule excludes Sub-13 and Sub-38 (eye-tracking
# recording never imported from the phone); Sub-1/10/11/12/15 were recorded before development and never used for
# V4, Sub-34/35/37 after the freeze.
EXT_EXCLUDED = {13, 38}
EXT_EARLIER = {1, 10, 11, 12, 15}


def ext_group(s) -> str:
    return "earlier" if int(s) in EXT_EARLIER else "post-freeze"


def c3b_external(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    """Unseen participants, per participant (T6) and pooled with paired tests against V4 (T6b).

    'scored' = the adaptation_test split (the split scored in the earlier paper); 'pure' = scored windows
    whose label purity matches the training QC (action share <= 0.10 or >= 0.90).
    """
    p = R.root / "_external" / "external_windows.csv"
    if not p.exists():
        return pd.DataFrame()
    W = keep(pd.read_csv(p))
    W = W[~W.subject_id.isin(EXT_EXCLUDED)]                     # excluded by design (acquisition failure)
    rows = []
    for (mdl, sid), g in W.groupby(["model", "subject_id"]):
        sc = g[g["split"].astype(str).str.contains("test")] if "split" in g else g
        pure = sc[(sc.active_frac <= 0.10) | (sc.active_frac >= 0.90)] if "active_frac" in sc else sc
        r = {"model": mdl, "subject": int(sid), "group": ext_group(sid), "n_scored": len(sc),
             "acc_scored": float((sc.pred == sc.y_task).mean() * 100),
             "acc_pure": float((pure.pred == pure.y_task).mean() * 100), "mean_conf": float(sc.conf.mean())}
        for col in ("r_EEG", "r_EMG", "r_ET", "u_sensor", "diss6"):
            if col in sc:
                r[col] = float(sc[col].mean())
        rows.append(r)
    T6 = pd.DataFrame(rows)
    if len(T6):
        loso = R.subj("V4", "task6_accuracy") * 100 if R.has("V4") else pd.Series(dtype=float)
        T6["loso_v4_accuracy_mean"] = loso.mean()
        T6["loso_v4_accuracy_min"] = loso.min()
        T6["loso_v4_accuracy_max"] = loso.max()
    T6.to_csv(out / "tables" / "T6_external_subjects.csv", index=False)
    if len(T6) and T6.subject.nunique() >= 3:
        acc = T6.pivot_table(index="subject", columns="model", values="acc_scored")
        rows_b = []
        for mdl in acc.columns:
            r = {"model": mdl, "n_subjects": int(acc[mdl].notna().sum()), "acc_mean": acc[mdl].mean()}
            for grp in ("earlier", "post-freeze"):
                sel = [s for s in acc.index if ext_group(s) == grp]
                r[f"acc_mean_{grp}"] = acc.loc[sel, mdl].mean() if sel else np.nan
                r[f"n_{grp}"] = len(sel)
            if mdl != "V4" and "V4" in acc:
                r.update({f"v4_minus_model_{k}": v for k, v in paired(acc["V4"], acc[mdl]).items()})
            rows_b.append(r)
        T6b = pd.DataFrame(rows_b)
        if "v4_minus_model_p" in T6b:
            T6b["v4_minus_model_p_holm"] = C.holm(T6b["v4_minus_model_p"].to_numpy(float))
        T6b.to_csv(out / "tables" / "T6b_external_pooled.csv", index=False)
    return T6


def c9_latency(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    rows = []
    for mdl in R.models:
        g = R.m[R.m.model == mdl]
        r = {"model": mdl, "params": int(g.n_params.iloc[0])}
        for col in ("ms_per_window_gpu", "ms_per_window_cpu", "train_seconds", "eval_seconds", "best_epoch"):
            if col in g:
                r[col + "_median"] = float(g[col].median())
        rows.append(r)
    T9 = pd.DataFrame(rows)
    lab = R.root / "_latency" / "latency_cpu_labpc.csv"      # CPU timing of the paper (v4_latency_cpu.py)
    if lab.exists():
        Lc = keep(pd.read_csv(lab))
        Lc = Lc[Lc.threads == 4][["model", "b1_ms", "b32_ms"]].rename(
            columns={"b1_ms": "cpu4_ms_per_window_b1", "b32_ms": "cpu4_ms_per_window_b32"})
        T9 = T9.merge(Lc, on="model", how="left")
        if "V4" in set(Lc.model):
            v = float(Lc.loc[Lc.model == "V4", "cpu4_ms_per_window_b1"].iloc[0])
            V["SC9"] = (bool(v <= 50.0), f"one V4 model on the lab CPU (4 threads): {v:.1f} ms per window "
                                         f"(target <=50 ms; decision stride 248 ms)")
    lat = R.root / "_latency" / "latency.csv"
    if lat.exists():
        L = keep(pd.read_csv(lat))
        T9 = T9.merge(L, on="model", how="left", suffixes=("", "_bench"))
        if "V4" in set(L.model) and "cpu_ms_per_window_b1" in L and "SC9" not in V:
            v = float(L.loc[L.model == "V4", "cpu_ms_per_window_b1"].iloc[0])
            V["SC9"] = (bool(v <= 50.0), f"one V4 model on CPU: {v:.1f} ms per window (budget 248 ms stride; target <=50 ms)")
    T9.to_csv(out / "tables" / "T9_latency.csv", index=False)
    return T9


ABL_METRICS = [  # key, label, unit scale
    ("clean", "Clean BAcc (pp)"), ("MR_std", "Mean robust BAcc, 17 standard (pp)"), ("MR_real", "Mean robust BAcc, realistic (pp)"),
    ("MR_heldout", "Mean robust BAcc, held-out (pp)"), ("S3", "BAcc without eye tracking (pp)"),
    ("rel_auroc_seen", "Reliability AUROC, seen"), ("rel_auroc_heldout", "Reliability AUROC, held-out"),
    ("cause_auroc", "Cause-attribution AUROC"), ("intent_auroc", "Intent flag AUROC (transition vs clean)"),
    ("paction_tracking", "Spearman p(action) vs action share")]


def _ablation_series(R: Results, mdl: str, key: str) -> pd.Series:
    cols = {"clean": "task6_balanced_accuracy", "MR_std": "MR_std", "MR_real": "MR_real", "MR_heldout": "MR_heldout",
            "S3": "main_S3_task6_balanced_accuracy"}
    if key in cols:
        return R.subj(mdl, cols[key]) * 100
    if key.startswith("rel_auroc") and "reliability" in PER_SUBJECT:
        P = PER_SUBJECT["reliability"]
        P = P[P.system == mdl]
        P = P[P.split == "heldout"] if key.endswith("heldout") else P[P.split.isin(["std", "real"])]
        return P.groupby("subject").auroc.mean()
    if key in ("cause_auroc", "intent_auroc") and "separation" in PER_SUBJECT:
        P = PER_SUBJECT["separation"]
        col = "cause_auc_seen" if key == "cause_auroc" else "intent_auc_transition_vs_clean"
        return P[P.system == mdl].set_index("subject")[col]
    if key == "paction_tracking" and "temporal" in PER_SUBJECT:
        P = PER_SUBJECT["temporal"]
        return P.loc[mdl]["spearman_paction_vs_share"] if mdl in P.index.get_level_values(0) else pd.Series(dtype=float)
    return pd.Series(dtype=float)


def c_ablations(R: Results, out: Path, T3: pd.DataFrame, T4: pd.DataFrame) -> pd.DataFrame:
    add_summaries(R)
    rows, long_rows = [], []
    for mdl in ["V4"] + ABLATIONS:
        if not R.has(mdl):
            continue
        r = {"model": mdl, "label": LABEL.get(mdl, mdl)}
        for key, lab in ABL_METRICS:
            s = _ablation_series(R, mdl, key)
            r[key] = s.mean() if len(s) else np.nan
            if mdl != "V4" and len(s):
                pr = paired(s, _ablation_series(R, "V4", key))
                r[f"{key}_delta_vs_V4"], r[f"{key}_p"] = pr["delta"], pr["p"]
                long_rows.append({"model": mdl, "label": LABEL.get(mdl, mdl), "metric": key, "metric_label": lab, **pr})
        rows.append(r)
    T2 = pd.DataFrame(rows)
    T2.to_csv(out / "tables" / "T2_ablations.csv", index=False)
    if long_rows:
        T2L = pd.DataFrame(long_rows)
        T2L["p_holm"] = holm_by(T2L, "p", ["metric"])        # family: all ablations on one metric
        T2L.to_csv(out / "tables" / "T2b_ablation_tests.csv", index=False)
        _fig_ablations(T2L, out)
    return T2


def _fig_ablations(T2L: pd.DataFrame, out: Path) -> None:
    show = [("clean", "Clean BAcc"), ("MR_heldout", "Robust BAcc,\nheld-out"), ("rel_auroc_heldout", "Reliability AUROC,\nheld-out"),
            ("cause_auroc", "Cause AUROC"), ("intent_auroc", "Intent flag AUROC"), ("paction_tracking", "p(action) tracking")]
    show = [s for s in show if s[0] in set(T2L.metric)]
    models = [m for m in ABLATIONS if m in set(T2L.model)]
    if not show or not models:
        return
    plt = _mpl()
    fig, axes = plt.subplots(1, len(show), figsize=(1.3 * len(show) + 1.6, 0.32 * len(models) + 1.0), sharey=True,
                             squeeze=False)
    y = np.arange(len(models))[::-1]
    for ax, (key, title) in zip(axes.ravel(), show):
        g = T2L[T2L.metric == key].set_index("model").reindex(models)
        sig = g.p_holm < 0.05
        ax.errorbar(g.delta, y, xerr=[g.delta - g.ci_lo, g.ci_hi - g.delta], fmt="none", ecolor="#c3c2b7", elinewidth=1)
        ax.scatter(g.delta[~sig], y[~sig.to_numpy()], s=14, facecolor="white", edgecolor=SLOT[0], zorder=3)
        ax.scatter(g.delta[sig], y[sig.to_numpy()], s=14, color=SLOT[0], zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", fontsize=7)
        ax.tick_params(axis="x", labelsize=6)
    axes[0, 0].set_yticks(y, [LABEL.get(m, m) for m in models], fontsize=6.5)
    fig.supxlabel("Change against the full model (ablation minus full; filled = Holm p < 0.05)", fontsize=7)
    fig.tight_layout()
    save_fig(fig, out, "F8_ablations")


# ============================================================================
# C10 — transfer learning to new subjects (few-shot + label-free reliability calibration)
# ============================================================================
TRANSFER_ARMS = ("temperature", "rel_label_free", "heads", "fusion", "full")
LABEL_ARMS = ("heads", "fusion", "full")                  # capacity ladder of the label-using arms
ARM_LABEL = {"zero_shot": "zero-shot", "temperature": "temperature only", "rel_label_free": "label-free reliability",
             "heads": "evidence heads", "fusion": "fusion stage", "full": "full fine-tuning"}
ARM_COLOR = {"full": SLOT[0], "heads": SLOT[1], "rel_label_free": SLOT[2], "temperature": SLOT[3], "fusion": SLOT[4]}
SEEN_REL = ("ET_INVALID75", "EMG_ATTEN25", "EEG_SNR0")
HELD_REL = ("ET_GAZEOFF3", "EMG_DRIFT2", "EEG_SPIKE2")


def c10_transfer(R: Results, out: Path, V: Dict) -> pd.DataFrame:
    fs = sorted((R.root / "_transfer" / "loso").glob("fold_*.csv"))
    rows = []
    if fs:
        L = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        S = L.groupby(["subject", "K", "arm", "scenario"]).mean(numeric_only=True).reset_index()

        def per_subj(K, arm, sc_list, col):
            g = S[(S.K == K) & (S.arm == arm) & (S.scenario.isin(sc_list))]
            return g.groupby("subject")[col].mean()
        degraded = [s for s in S.scenario.unique() if s != "S0"]
        for K in sorted(S.K.unique()):
            ps = []
            for arm in TRANSFER_ARMS:
                r = {"K": int(K), "arm": arm, "n_subjects": int(S[(S.K == K) & (S.arm == arm)].subject.nunique())}
                for key, scs, col, scale in (("clean_bacc", ["S0"], "bacc", 100), ("degraded_bacc", degraded, "bacc", 100),
                                             ("clean_ece", ["S0"], "ece", 100), ("rel_auroc_seen", SEEN_REL, "rel_auroc", 1),
                                             ("rel_auroc_heldout", HELD_REL, "rel_auroc", 1)):
                    a, b = per_subj(K, arm, scs, col) * scale, per_subj(K, "zero_shot", scs, col) * scale
                    pr = paired(a, b)
                    r[f"{key}_zero_shot"] = b.mean()
                    r[f"{key}_adapted"] = a.mean()
                    r[f"{key}_delta"], r[f"{key}_ci_lo"], r[f"{key}_ci_hi"] = pr["delta"], pr["ci_lo"], pr["ci_hi"]
                    r[f"{key}_wins"], r[f"{key}_p"] = pr["wins"], pr["p"]
                ps.append(r["clean_bacc_p"])
                rows.append(r)
            for r, h in zip(rows[-len(TRANSFER_ARMS):], C.holm(ps)):
                r["clean_bacc_p_holm"] = h
    T10 = pd.DataFrame(rows)
    if len(T10):
        T10.to_csv(out / "tables" / "T10_transfer_loso.csv", index=False)
        k0 = T10.K.min()
        lab = T10[(T10.K == k0) & T10.arm.isin(list(LABEL_ARMS))]
        ok_a = bool(((lab.clean_bacc_delta > 0) & (lab.clean_bacc_p_holm < 0.05)).any())
        lf = T10[(T10.K == k0) & (T10.arm == "rel_label_free")]
        ok_b = bool(len(lf) and lf.rel_auroc_seen_delta.iloc[0] > 0 and lf.rel_auroc_seen_p.iloc[0] < 0.05
                    and lf.clean_bacc_delta.iloc[0] >= -0.5)
        lab_ok = lab.dropna(subset=["clean_bacc_delta"])            # paired tests need >= 3 subjects
        best = lab_ok.loc[lab_ok.clean_bacc_delta.idxmax()] if len(lab_ok) else None
        V["SC10"] = (ok_a and ok_b,
                     (f"{k0} trials/class: best label-using arm {best.arm} {best.clean_bacc_delta:+.2f} pp clean BAcc "
                      f"(Holm p {best.clean_bacc_p_holm:.3g}); " if best is not None else "")
                     + (f"label-free reliability: AUROC {lf.rel_auroc_seen_delta.iloc[0]:+.3f} (p {lf.rel_auroc_seen_p.iloc[0]:.3g}), "
                        f"clean BAcc {lf.clean_bacc_delta.iloc[0]:+.2f} pp" if len(lf) else ""))
        _fig_transfer(T10, out)
        # Capacity ladder (concept-paper hypothesis): does the arm that helps most move up with the budget?
        cap = []
        for K in sorted(S.K.unique()):
            g = T10[(T10.K == K) & T10.arm.isin(list(LABEL_ARMS))].dropna(subset=["clean_bacc_delta"])
            best_arm = g.loc[g.clean_bacc_delta.idxmax(), "arm"] if len(g) else None
            for hi, lo in (("fusion", "heads"), ("full", "fusion"), ("full", "heads")):
                pr = paired(per_subj(K, hi, ["S0"], "bacc") * 100, per_subj(K, lo, ["S0"], "bacc") * 100)
                cap.append({"K": int(K), "best_label_arm": best_arm, "comparison": f"{hi} - {lo}", **pr})
        CAP = pd.DataFrame(cap)
        if len(CAP):
            CAP["p_holm"] = holm_by(CAP, "p", ["K"])
            CAP.to_csv(out / "tables" / "T10c_capacity_ladder.csv", index=False)
    # unseen participants: per participant (T10b) and pooled with paired tests against zero-shot (T10d)
    fx = sorted((R.root / "_transfer" / "external").glob("sub_*.csv"))
    if fx:
        X = pd.concat([pd.read_csv(f) for f in fx], ignore_index=True)
        X = X[~X.subject.isin(EXT_EXCLUDED)]
        g = X[X.window_set == "scored"]
        tab = g.pivot_table(index=["subject", "arm"], columns="scenario", values="bacc").mul(100)
        tab["degraded_mean"] = tab.drop(columns=["S0"], errors="ignore").mean(axis=1)
        rel = g[g.scenario.isin(SEEN_REL)].groupby(["subject", "arm"]).rel_auroc.mean().rename("rel_auroc_seen")
        ece_ = g[g.scenario == "S0"].set_index(["subject", "arm"]).ece.mul(100).rename("clean_ece")
        tab = tab.join(rel).join(ece_)
        tab.round(3).to_csv(out / "tables" / "T10b_transfer_external.csv")
        per = {"clean_bacc": tab["S0"].unstack("arm"), "degraded_bacc": tab["degraded_mean"].unstack("arm"),
               "rel_auroc_seen": tab["rel_auroc_seen"].unstack("arm"), "clean_ece": tab["clean_ece"].unstack("arm")}
        rows_d = []
        for arm in [a for a in TRANSFER_ARMS if a in per["clean_bacc"]]:
            r = {"arm": arm, "n_subjects": int(per["clean_bacc"][arm].notna().sum())}
            for key, M in per.items():
                if "zero_shot" not in M:
                    continue
                pr = paired(M[arm], M["zero_shot"])
                r[f"{key}_zero_shot"], r[f"{key}_adapted"] = M["zero_shot"].mean(), M[arm].mean()
                r.update({f"{key}_{k}": pr[k] for k in ("delta", "ci_lo", "ci_hi", "wins", "losses", "p")})
            for grp in ("earlier", "post-freeze"):
                sel = [s for s in per["clean_bacc"].index if ext_group(s) == grp]
                d = per["clean_bacc"].loc[sel, arm] - per["clean_bacc"].loc[sel, "zero_shot"] if sel else pd.Series(dtype=float)
                r[f"clean_bacc_delta_{grp}"], r[f"n_{grp}"] = d.mean(), len(sel)
            rows_d.append(r)
        if rows_d:
            T10d = pd.DataFrame(rows_d)
            T10d["clean_bacc_p_holm"] = C.holm(T10d["clean_bacc_p"].to_numpy(float))
            T10d.to_csv(out / "tables" / "T10d_transfer_external_pooled.csv", index=False)
    return T10


def _fig_transfer(T10: pd.DataFrame, out: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, key, title, unit in ((axes[0], "clean_bacc", "Clean accuracy gain", "pp"),
                                 (axes[1], "clean_ece", "Calibration error change", "pp"),
                                 (axes[2], "rel_auroc_seen", "Reliability AUROC change", "")):
        for ai, arm in enumerate(TRANSFER_ARMS):
            g = T10[T10.arm == arm].sort_values("K")
            if g.empty:
                continue
            dodge = (ai - (len(TRANSFER_ARMS) - 1) / 2) * 0.18          # side by side, error bars stay readable
            ax.errorbar(g.K + dodge, g[f"{key}_delta"], yerr=[g[f"{key}_delta"] - g[f"{key}_ci_lo"], g[f"{key}_ci_hi"] - g[f"{key}_delta"]],
                        color=ARM_COLOR[arm], marker="o", ms=3.5, lw=1.5, capsize=2, label=ARM_LABEL[arm])
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(sorted(T10.K.unique()))
        ax.set_xlabel("Calibration trials per class")
        ax.set_ylabel(f"Change vs zero-shot{' (' + unit + ')' if unit else ''}")
        ax.set_title(title, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save_fig(fig, out, "F11_transfer_learning")


# ============================================================================
# C11 — V4 outputs on new subjects (Sub-34/35/37), aligned to movement onset
# ============================================================================
def c11_new_subject_outputs(R: Results, out: Path) -> pd.DataFrame:
    p = R.root / "_external" / "external_windows.csv"
    if not p.exists():
        return pd.DataFrame()
    W = pd.read_csv(p)
    W = W[(W.model == "V4") & ~W.subject_id.isin(EXT_EXCLUDED)].copy()
    if W.empty or "dist_to_onset_s" not in W:
        return pd.DataFrame()
    W["cued"] = W.trial_key.astype(str).str.extract(r"_T(\d)")[0].astype(float)
    A = W[W.cued > 0].copy()
    A["t"] = A.dist_to_onset_s + 1.0                      # window END relative to onset (as in Fig. 9)
    A["p_cued"] = [row[f"p{int(c)}"] for c, (_, row) in zip(A.cued, A.iterrows())]
    A["bin"] = pd.cut(A.t, np.arange(-2.0, 5.01, 0.25))
    cols = [c for c in ("p_cued", "r_EEG", "r_EMG", "r_ET", "u_sensor", "diss6") if c in A]
    CUR = A.groupby(["subject_id", "bin"], observed=True)[cols].mean().reset_index()
    CUR["t"] = [b.mid for b in CUR.bin]
    CUR.drop(columns="bin").to_csv(out / "tables" / "T11_new_subject_outputs.csv", index=False)
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharex=True)
    subs = sorted(CUR.subject_id.unique())
    # neutral inks: the sensor colours (EEG/EMG/ET) are taken by the middle panel
    grp_col = {"earlier": "#9A9A9A", "post-freeze": "#2B2B2B"}
    for s in subs:
        g = CUR[CUR.subject_id == s]
        axes[0].plot(g.t, g.p_cued, color=grp_col[ext_group(s)], lw=1.0, alpha=0.9)
    from matplotlib.lines import Line2D
    n_grp = {k: sum(ext_group(s) == k for s in subs) for k in grp_col}
    axes[0].legend(handles=[Line2D([], [], color=c, label=f"{k} ({n_grp[k]})") for k, c in grp_col.items() if n_grp[k]],
                   loc="upper left", bbox_to_anchor=(0.0, 0.84), fontsize=6.0, handlelength=1.2)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("P(cued task)")
    axes[0].set_title("Belief in the cued task", loc="left")
    M = CUR.groupby("t")[cols].mean()
    for m in C.MODALITIES:
        if f"r_{m}" in M:
            axes[1].plot(M.index, M[f"r_{m}"], color=MOD_COLOR[m], label=m)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"Sensor reliability r (mean of {len(subs)})", loc="left")
    axes[1].legend(loc="lower right", fontsize=6.5)
    for col, c, lab in (("diss6", SLOT[4], "ambiguity"), ("u_sensor", SLOT[3], "sensor uncertainty")):
        if col in M:
            axes[2].plot(M.index, M[col], color=c)
            axes[2].annotate(lab, (M.index[-1], M[col].iloc[-1]), xytext=(3, 0), textcoords="offset points",
                             fontsize=6.5, color=INK2, va="center")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_title(f"Uncertainty (mean of {len(subs)})", loc="left")
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel("Time from onset (s)")
    fig.tight_layout()
    save_fig(fig, out, "F12_new_subject_outputs")
    return CUR


# ============================================================================
# C12 — how much each sensor contributes (RQ5): exact Shapley values
# ============================================================================
def c12_contribution(R: Results, out: Path) -> pd.DataFrame:
    """Exact Shapley values over all 7 non-empty sensor subsets (v(empty) = chance 1/6; phi sums to v(all) - chance).

    trained     v(S) = clean BAcc of the clean-trained concat model built for exactly the sensors in S
                (what each sensor adds when the model is designed for it)
    test-time   v(S) = BAcc of one trained fused model when only the sensors in S remain (S0-S6)
                (how much that model relies on each sensor)
    """
    views = []
    if all(R.has(m) for m in COALITION_MODEL.values()):
        views.append(("trained (clean concat)", "Concat3_Clean",
                      {k: (m, "task6_balanced_accuracy") for k, m in COALITION_MODEL.items()}))
    for mdl in [m for m in PRIMARY if R.has(m)]:
        views.append(("test-time removal", mdl, {keep: (mdl, scen_cols([sc])[0]) for sc, keep in REMOVAL_KEEP.items()}))
    rows = []
    for view, mdl, spec in views:
        series = {frozenset(k): R.subj(m, col) for k, (m, col) in spec.items()}
        if any(s.empty for s in series.values()):
            continue
        subs = sorted(set.intersection(*[set(s.dropna().index) for s in series.values()]))
        for s_ in subs:
            v = {k: float(ser[s_]) for k, ser in series.items()}
            v[frozenset()] = CHANCE6
            for mod, val in shapley3(v).items():
                rows.append({"view": view, "model": mdl, "subject": s_, "modality": mod, "phi": val * 100,
                             "gain_over_chance": (v[frozenset(C.MODALITIES)] - CHANCE6) * 100})
    if not rows:
        return pd.DataFrame()
    L = pd.DataFrame(rows)
    out_rows = []
    for (view, mdl), g in L.groupby(["view", "model"]):
        for mod in C.MODALITIES:
            x = g[g.modality == mod].set_index("subject").phi
            st = one_sample(x)
            out_rows.append({"view": view, "model": mdl, "modality": mod, "phi_pp": x.mean(), "ci_lo": st["ci_lo"],
                             "ci_hi": st["ci_hi"], "p_vs_0": st["p"], "subjects_positive": int((x > 0).sum()),
                             "n_subjects": len(x), "share_of_gain": x.mean() / g.gain_over_chance.mean()
                             if g.gain_over_chance.mean() >= 5.0 else np.nan})       # undefined near chance
    T = pd.DataFrame(out_rows)
    T["p_holm"] = holm_by(T, "p_vs_0", ["view", "model"])
    T.to_csv(out / "tables" / "T12_modality_contribution.csv", index=False)
    _fig_contribution(R, T, out)
    return T


def _fig_contribution(R: Results, T: pd.DataFrame, out: Path) -> None:
    best = R.best_ct()
    bars = [("trained (clean concat)", "Concat3_Clean", INK2, "trained for that sensor set (clean concat)"),
            ("test-time removal", "V4", MODEL_COLOR["V4"], f"{LABEL['V4']}, sensors removed at test time")]
    if best:
        bars.append(("test-time removal", best, BEST_CT_COLOR, f"{LABEL.get(best, best)}, sensors removed at test time"))
    bars = [b for b in bars if ((T.view == b[0]) & (T.model == b[1])).any()]
    if not bars:
        return
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    w = 0.8 / len(bars)
    for i, (view, mdl, col, lab) in enumerate(bars):
        g = T[(T.view == view) & (T.model == mdl)].set_index("modality").reindex(list(C.MODALITIES))
        x = np.arange(3) + i * w - 0.4 + w / 2
        ax.bar(x, g.phi_pp, width=w * 0.9, color=col, label=lab)
        ax.errorbar(x, g.phi_pp, yerr=[g.phi_pp - g.ci_lo, g.ci_hi - g.phi_pp], fmt="none", ecolor=INK, elinewidth=0.8,
                    capsize=1.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(3), list(C.MODALITIES))
    ax.set_ylabel("Shapley value (pp of balanced accuracy)")
    ax.set_title("Contribution of each sensor (exact Shapley, 95 % CI)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=6.5)   # below: never covers bars
    save_fig(fig, out, "F13_modality_contribution")


# ============================================================================
# C13 — real eye-tracker loss: does the robot get false "action" triggers?
# ============================================================================
def c13_real_lowET(R: Results, out: Path) -> pd.DataFrame:
    """The 12,094 windows Phase 5 rejected for low eye-tracking coverage (98 % REST): accuracy and false-action
    rate (REST decoded as an action) vs the same model on clean REST windows, overall and by real ET coverage."""
    if R.extra_manifest is None:
        return pd.DataFrame()
    em = R.extra_manifest.set_index("window_id")
    rows = []
    for mdl in [m for m in PRIMARY + ABLATIONS + ["Concat3_Clean", "EEG_EMG_Clean"] if R.has(m)]:
        for _, ft in R.fits(mdl).iterrows():
            lg = R.npz(mdl, int(ft.fold_id), int(ft.seed), "logits")
            if lg is None or "extra__S0__task" not in lg:
                continue
            ex = em.reindex(lg["extra__window_id"])
            low = ex["kind"].to_numpy() == "low_et"
            if not low.any():
                continue
            y, pred = lg["extra__y_task"][low], lg["extra__S0__task"][low].argmax(1)
            cov = ex["cov_et"].to_numpy(float)[low]
            rest = y == 0
            ym, pm = lg["main__y_task"], lg["main__S0__task"].argmax(1)
            row = {"model": mdl, "subject": int(ft.subject), "n_lowET": int(low.sum()),
                   "acc_lowET": float((pred == y).mean() * 100),
                   "false_action_lowET": float((pred[rest] != 0).mean() * 100) if rest.any() else np.nan,
                   "false_action_clean_rest": float((pm[ym == 0] != 0).mean() * 100) if (ym == 0).any() else np.nan,
                   "acc_action_lowET": float((pred[~rest] == y[~rest]).mean() * 100) if (~rest).any() else np.nan}
            row["extra_false_action_from_ET_loss"] = row["false_action_lowET"] - row["false_action_clean_rest"]
            for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75)):
                sel = rest & (cov >= lo) & (cov < hi)
                row[f"false_action_cov{int(lo * 100)}_{int(hi * 100)}"] = float((pred[sel] != 0).mean() * 100) if sel.any() else np.nan
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    P = pd.DataFrame(rows).groupby(["model", "subject"]).mean(numeric_only=True)
    T = P.groupby("model").mean()
    T.to_csv(out / "tables" / "T13_real_lowET.csv")
    if "V4" in P.index.get_level_values(0):
        tr_ = []
        for met in ("acc_lowET", "false_action_lowET", "extra_false_action_from_ET_loss"):
            for other in [m for m in P.index.get_level_values(0).unique() if m != "V4"]:
                tr_.append({"metric": met, "comparator": other, **paired(P.loc["V4"][met], P.loc[other][met])})
        TT = pd.DataFrame(tr_)
        TT["p_holm"] = holm_by(TT, "p", ["metric"])
        TT.to_csv(out / "tables" / "T13b_real_lowET_tests.csv", index=False)
    return T


# ============================================================================
# C14 — negative control (window-level / trial-level split vs LOSO), C15 seed variance, C0 dataset
# ============================================================================
def c14_negctrl(R: Results, out: Path) -> pd.DataFrame:
    fs = sorted((R.root / "_negctrl").glob("fold_*.csv"))
    if not fs:
        return pd.DataFrame()
    L = keep(pd.concat([pd.read_csv(f) for f in fs], ignore_index=True))
    rows = []
    for proto, g in L.groupby("protocol"):
        loso = g[g.scored_model == "LOSO"].set_index("subject").bacc * 100
        leak = g[g.scored_model != "LOSO"].set_index("subject").bacc * 100
        pr = paired(leak, loso)
        rows.append({"protocol": f"{proto}-level split", "bacc_split": leak.mean(), "bacc_LOSO_same_windows": loso.mean(),
                     "optimism_pp": pr["delta"], "ci_lo": pr["ci_lo"], "ci_hi": pr["ci_hi"], "p": pr["p"],
                     "n_subjects": pr["n"], "smoke_or_limited": bool((g.limit_batches > 0).any())})
    T = pd.DataFrame(rows)
    T.to_csv(out / "tables" / "T14_negative_control.csv", index=False)
    return T


def c15_seeds(R: Results, out: Path) -> pd.DataFrame:
    add_summaries(R)
    rows = []
    for mdl in R.models:
        g = R.m[R.m.model == mdl]
        if g.seed.nunique() < 2:
            continue
        r = {"model": mdl, "n_seeds": g.seed.nunique()}
        for k, col in (("clean", "task6_balanced_accuracy"), ("MR_std", "MR_std")):
            per_seed = g.groupby("seed")[col].mean() * 100
            r[f"{k}_sd_across_seeds"], r[f"{k}_range_across_seeds"] = per_seed.std(ddof=1), per_seed.max() - per_seed.min()
            r[f"{k}_mean_within_subject_sd"] = (g.groupby("subject")[col].std(ddof=1) * 100).mean()
        rows.append(r)
    T = pd.DataFrame(rows)
    if len(T):
        T.to_csv(out / "tables" / "T15_seed_variance.csv", index=False)
    return T


def c16_setup_tables(R: Results, out: Path) -> pd.DataFrame:
    """Methods tables exported from the code that ran: every hyperparameter, and the degradation library
    (each condition with family, sensors, severity, split, training pools and its mean integrity target)."""
    from dataclasses import asdict
    import v4_models as Mo
    import v4_train as TR
    import v4_transfer as TF
    hp = []
    for group, obj in (("training", TR.CFG), ("V4 fusion", Mo.V4Config()), ("encoder (all models)", Mo.ENC),
                       ("transfer learning", TF.ACFG)):
        hp += [{"group": group, "name": k, "value": v} for k, v in asdict(obj).items()]
    hp += [{"group": "evidence", "name": "evidence clamp |o|", "value": Mo.EVID_CLAMP},
           {"group": "evaluation", "name": "window / stride (samples at 250 Hz)", "value": f"{C.T_WIN} / {C.STRIDE}"},
           {"group": "evaluation", "name": "accumulation lambda (pre-declared)", "value": 0.5},
           {"group": "evaluation", "name": "seeds V4 / ablations / baselines", "value": "5 / 3 / 5"}]
    pd.DataFrame(hp).to_csv(out / "tables" / "T16_hyperparameters.csv", index=False)
    rows = []
    qs = [q for q in (R.quality(f) for f in sorted(R.m.fold_id.unique())) if q is not None]
    for s in D.EVAL_MAIN:
        sp = D.SPECS[s]
        tgt = [float(q[f"main__{s}__target"][:, sp["mods"]].mean()) for q in qs
               if f"main__{s}__target" in q and sp["mods"] and sp["split"] not in ("removal", "analysis")]
        rows.append({"scenario": s, "family": sp["family"], "split": sp["split"],
                     "sensors": "+".join(C.MODALITIES[i] for i in sp["mods"]), "severity": round(sp["severity"], 3),
                     "in_train_pool_std": s in D.TRAIN_POOL_STD, "in_train_pool_full": s in D.TRAIN_POOL_FULL,
                     "mean_integrity_target_damaged_sensor": float(np.mean(tgt)) if tgt else np.nan})
    T = pd.DataFrame(rows)
    T.to_csv(out / "tables" / "T17_degradation_library.csv", index=False)
    return T


def c0_dataset(R: Results, out: Path) -> pd.DataFrame:
    """Windows per held-out subject and class, plus the extra (transition / real low-ET) windows."""
    base = "V4" if R.has("V4") else R.models[0]
    rows = []
    em = R.extra_manifest.set_index("window_id") if R.extra_manifest is not None else None
    mm = R.main_manifest.set_index("window_id") if R.main_manifest is not None else None
    for _, ft in R.fits(base).drop_duplicates("fold_id").iterrows():
        lg = R.npz(base, int(ft.fold_id), int(ft.seed), "logits")
        if lg is None:
            continue
        y = lg["main__y_task"]
        r = {"subject": int(ft.subject), "fold": int(ft.fold_id), "main_windows": len(y)}
        for k in range(6):
            r[f"main_{CLASS_NAMES[k]}"] = int((y == k).sum())
        if mm is not None:
            r["trials"] = int(mm.reindex(lg["main__window_id"]).trial_key.nunique())
        if em is not None and "extra__window_id" in lg:
            kinds = em.reindex(lg["extra__window_id"])["kind"].value_counts()
            r["transition_windows"] = int(kinds.get("transition", 0))
            r["low_et_windows"] = int(kinds.get("low_et", 0))
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("subject")
    if len(T):
        tot = T.drop(columns=["subject", "fold"]).sum(numeric_only=True)
        T = pd.concat([T, pd.DataFrame([{"subject": "total", **tot.to_dict()}])], ignore_index=True)
        T.to_csv(out / "tables" / "T0_dataset.csv", index=False)
    return T


# ============================================================================
# Integrity + driver
# ============================================================================
def integrity(R: Results, out: Path) -> List[str]:
    import v4_train as TR
    notes = []
    folds = sorted(R.m.fold_id.unique())
    for mdl in R.models:
        exp = set(TR.REGISTRY[mdl]["seeds"]) if mdl in TR.REGISTRY else set()
        g = R.m[R.m.model == mdl]
        missing = [(int(f), int(s)) for f in folds for s in exp if not ((g.fold_id == f) & (g.seed == s)).any()]
        if missing:
            notes.append(f"{mdl}: {len(missing)} fits missing, e.g. {missing[:4]}")
    nt = R.m.groupby("fold_id").n_test.nunique()
    if (nt > 1).any():
        notes.append(f"folds with different n_test across models: {nt[nt > 1].index.tolist()}")
    if "v4_contract" in R.m and R.m.v4_contract.nunique() > 1:
        notes.append(f"several V4 contracts: {R.m.v4_contract.unique().tolist()}")
    if "limit_batches" in R.m and (R.m.limit_batches.fillna(0) > 0).any():
        notes.append("SMOKE/LIMITED fits present (limit_batches>0): results are not publishable")
    if "n_train_transitions" in R.m:
        want = R.m.model.map(lambda m: bool(TR.REGISTRY.get(m, {}).get("transitions", True)))
        has = R.m.n_train_transitions.fillna(0) > 0
        if has[want].nunique() > 1:
            notes.append("fits trained with AND without transition windows are mixed: re-run with one protocol")
        if has[~want].any():
            notes.append("a model registered WITHOUT transition training (V4_NoTrans) was trained with transitions")
    (out / "integrity.txt").write_text("\n".join(notes) if notes else "ALL INTEGRITY CHECKS PASS")
    return notes


# ============================================================================
# One page of headline numbers, organized by research question (read this to write the paper)
# ============================================================================
def _num(x, nd: int = 2) -> str:
    try:
        return "NA" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_paper_numbers(R: Results, out: Path, V: Dict, notes: List[str]) -> None:
    t = out / "tables"
    rd = lambda n, **kw: pd.read_csv(t / n, **kw) if (t / n).exists() else None  # noqa: E731
    L = ["# Headline numbers (generated by v4_analysis.py; every number names its source table)", ""]
    L += ["Integrity: " + ("ALL CHECKS PASS" if not notes else "; ".join(notes)), ""]
    L += ["## Pre-declared criteria"] + [f"- {k}: {'PASS' if v[0] else 'FAIL'} - {v[1]}" for k, v in sorted(
        V.items(), key=lambda kv: int(kv[0][2:]))] + [""]
    best = R.best_ct()

    def sec(title, fn):
        L.append(f"## {title}")
        try:
            fn()
        except Exception as e:                                  # a missing input must never stop the summary
            L.append(f"- not available ({type(e).__name__}: {e})")
        L.append("")

    def rq1():
        T1 = rd("T1_main_comparison.csv").set_index("model")
        v = T1.loc["V4"]
        L.append(f"- V4 clean six-class BAcc {_num(v.clean_bacc)} % (95 % CI {_num(v.clean_bacc_ci_lo)}-{_num(v.clean_bacc_ci_hi)}), "
                 f"macro-F1 {_num(v.clean_f1)} %, REST-vs-action BAcc {_num(v.get('action_bacc'))} % [T1]")
        for m in [x for x in (best, "TMC_CT") if x in T1.index]:
            r = T1.loc[m]
            L.append(f"- vs {LABEL.get(m, m)}: clean {_num(r.clean_bacc_delta)} pp (CI {_num(r.clean_bacc_ci_lo)} to "
                     f"{_num(r.clean_bacc_ci_hi)}, Holm p {_num(r.clean_bacc_p_holm, 3)}); MR_std {_num(r.MR_std_delta)} pp "
                     f"(Holm p {_num(r.MR_std_p_holm, 3)}); held-out {_num(r.MR_heldout_delta)} pp [T1]")
        L.append(f"- V4 mean robust BAcc: standard {_num(v.MR_std)} %, realistic {_num(v.MR_real)} %, held-out "
                 f"{_num(v.MR_heldout)} %; worst condition {v.get('worst_condition')} {_num(v.get('worst_condition_bacc'))} %; "
                 f"worst-20 %-subjects {_num(v.get('cvar20_MR_std'))} % [T1, T1b]")
        T14 = rd("T14_negative_control.csv")
        if T14 is not None:
            for _, r in T14.iterrows():
                L.append(f"- negative control, {r.protocol}: {_num(r.bacc_split)} % vs LOSO {_num(r.bacc_LOSO_same_windows)} % "
                         f"on the same windows (optimism {_num(r.optimism_pp)} pp, p {_num(r.p, 3)}) [T14]")
        T6b = rd("T6b_external_pooled.csv")
        if T6b is not None:
            for _, r in T6b.sort_values("acc_mean", ascending=False).iterrows():
                vs = (f"; V4 minus model {_num(r.get('v4_minus_model_delta'))} pp (wins {_num(r.get('v4_minus_model_wins'), 0)}/"
                      f"{int(r.n_subjects)}, Holm p {_num(r.get('v4_minus_model_p_holm'), 3)})") if r.model != "V4" else ""
                L.append(f"- unseen participants, {LABEL.get(r.model, r.model)}: {_num(r.acc_mean)} % window accuracy "
                         f"(n {int(r.n_subjects)}; earlier {_num(r.acc_mean_earlier)} %, post-freeze {_num(r['acc_mean_post-freeze'])} %)"
                         + vs + " [T6b]")

    def rq2():
        T8 = rd("T8_evolving_intent.csv")
        if T8 is not None:
            r = T8.iloc[0]
            L.append(f"- time to a stable correct decision: accumulated {_num(r.ttd_accumulated_median_s)} s vs single window "
                     f"{_num(r.ttd_single_median_s)} s (p {_num(r.ttd_wilcoxon_p, 3)}) [T8]")
        PS = rd("T8c_precue_summary.csv")
        if PS is not None:
            for src in ("ET", "ET_only_GAZE2D", "fused"):
                g = PS[PS.source == src]
                if len(g):
                    L.append(f"- upcoming task before the cue, {src}: {_num(g.trial_acc.iloc[0] * 100, 1)} % of trials, above "
                             f"chance in {int(g.subjects_above_chance.iloc[0])}/{int(g.n_subjects.iloc[0])} subjects [T8c]")
        TD = rd("T8d_temporal_all_models.csv", index_col=0)
        if TD is not None:
            for m in [x for x in ("V4", best, "V4_NoTrans") if x in TD.index]:
                r = TD.loc[m]
                L.append(f"- {LABEL.get(m, m)}: Spearman p(action) vs action share {_num(r.get('spearman_paction_vs_share'))}, "
                         f"onset detected after {_num(r.get('onset_detection_delay_s'))} s, false action before onset "
                         f"{_num(r.get('false_action_rate_before_onset', np.nan) * 100, 1)} %, class flips clean "
                         f"{_num(r.get('flip_rate_S0', np.nan) * 100, 1)} % / 75 % gaze invalid "
                         f"{_num(r.get('flip_rate_ET_INVALID75', np.nan) * 100, 1)} % [T8d]")

    def rq3():
        S = rd("T3b_reliability_summary.csv", index_col=0)
        for m in [x for x in ("V4", "RAW_LR", "TMC_CT", "V4_E2E", "V4_HingeRel") if x in S.index]:
            r = S.loc[m]
            L.append(f"- {LABEL.get(m, m)}: AUROC std {_num(r.get('auroc_std'), 3)} / realistic {_num(r.get('auroc_real'), 3)} / "
                     f"held-out {_num(r.get('auroc_heldout'), 3)}; AUPRC held-out {_num(r.get('auprc_heldout'), 3)}; "
                     f"localization {_num(r.get('loc_acc_damaging_real', np.nan) * 100, 1)} % (realistic, chance 33 %); "
                     f"undamaged-sensor r drop {_num(r.get('coll_drop_real'), 3)} [T3b]")
        E = rd("T3e_real_et_loss.csv")
        if E is not None and "V4" in set(E.system):
            r = E.set_index("system").loc["V4"]
            L.append(f"- real eye-tracker loss: Spearman(r_ET, coverage) {_num(r.spearman_mean, 3)} (CI {_num(r.ci_lo, 3)} to "
                     f"{_num(r.ci_hi, 3)}), positive in {int(r.subjects_positive)}/{int(r.n_subjects)} subjects [T3e]")
        Q = rd("T3c_equivalence_transition_vs_clean.csv")
        if Q is not None:
            q = Q[Q.system == "V4"]
            L.append("- r on clean transition windows = r on clean pure windows (90 % CI within +/-0.02): " + ", ".join(
                f"{r.modality} {'yes' if r['equivalent_within_0.02'] else 'no'} ({_num(r.mean_diff, 3)})" for _, r in q.iterrows())
                + " [T3c]")

    def rq4():
        T4 = rd("T4_separation.csv", index_col=0)
        for m in [x for x in ("V4", "TMC_CT", "CONF", "RAW_LR") if x in T4.index]:
            r = T4.loc[m]
            L.append(f"- {LABEL.get(m, m)}: cause AUROC {_num(r.cause_auc_seen, 3)} (held-out {_num(r.cause_auc_heldout, 3)}, "
                     f"least-confident quarter {_num(r.cause_auc_lowconf, 3)}); intent flag on transitions "
                     f"{_num(r.intent_auc_transition_vs_clean, 3)}; sensor flag on transitions "
                     f"{_num(r.sensor_auc_transition_vs_clean, 3)} [T4]")
        DR = rd("T4e_deferral_reasons.csv", index_col=0)
        if DR is not None:
            L.append("- deferral reason correct (balanced acc., cross-fitted threshold): " + ", ".join(
                f"{LABEL.get(m, m)} {_num(DR.loc[m, 'reason_bacc'] * 100, 1)} %" for m in DR.index) + " [T4e]")
        T7 = rd("T7_calibration.csv", index_col=0)
        if T7 is not None and "V4" in T7.index:
            L.append(f"- ECE clean {_num(T7.loc['V4', 'ece_S0'])} -> 75 % gaze invalid {_num(T7.loc['V4', 'ece_ET_INVALID75'])} "
                     f"(drift {_num(T7.loc['V4'].get('ece_drift_inv75'))} pp); AURC {_num(T7.loc['V4'].get('aurc_S0'), 3)} -> "
                     f"{_num(T7.loc['V4'].get('aurc_ET_INVALID75'), 3)} [T7]")
        T13 = rd("T13_real_lowET.csv", index_col=0)
        if T13 is not None:
            for m in [x for x in ("V4", best, "TMC_CT") if x in T13.index]:
                L.append(f"- real ET loss, {LABEL.get(m, m)}: REST decoded as action {_num(T13.loc[m, 'false_action_lowET'], 1)} % "
                         f"(clean REST {_num(T13.loc[m, 'false_action_clean_rest'], 1)} %) [T13]")

    def rq5():
        T12 = rd("T12_modality_contribution.csv")
        if T12 is not None:
            for (view, m), g in T12.groupby(["view", "model"]):
                if m in ("V4", "Concat3_Clean", best):
                    L.append(f"- Shapley, {view}, {LABEL.get(m, m)}: " + ", ".join(
                        f"{r.modality} {_num(r.phi_pp)} pp (CI {_num(r.ci_lo)} to {_num(r.ci_hi)}, Holm p {_num(r.p_holm, 3)})"
                        for _, r in g.iterrows()) + " [T12]")
        T5 = rd("T5b_learned_dependence.csv")
        if T5 is not None:
            g = T5[T5.model == "V4"]
            L.append("- V4 learned dependence (trained-without minus lost-at-test, pp): " + ", ".join(
                f"{r.lost} {_num(r.penalty)}" for _, r in g.iterrows()) + " [T5b]")
        T10 = rd("T10_transfer_loso.csv")
        if T10 is not None:
            for _, r in T10[T10.K == T10.K.min()].iterrows():
                L.append(f"- transfer, {int(r.K)} trials/class, {ARM_LABEL.get(r.arm, r.arm)}: clean BAcc "
                         f"{_num(r.clean_bacc_delta)} pp (Holm p {_num(r.get('clean_bacc_p_holm'), 3)}), reliability AUROC "
                         f"{_num(r.rel_auroc_seen_delta, 3)} [T10]")
        T10d = rd("T10d_transfer_external_pooled.csv")
        if T10d is not None:
            for _, r in T10d.iterrows():
                L.append(f"- transfer, unseen participants (n {int(r.n_subjects)}), {ARM_LABEL.get(r.arm, r.arm)}: clean BAcc "
                         f"{_num(r.clean_bacc_zero_shot)} -> {_num(r.clean_bacc_adapted)} % ({_num(r.clean_bacc_delta)} pp, "
                         f"wins {_num(r.clean_bacc_wins, 0)}, Holm p {_num(r.clean_bacc_p_holm, 3)}; earlier "
                         f"{_num(r.clean_bacc_delta_earlier)} pp, post-freeze {_num(r['clean_bacc_delta_post-freeze'])} pp); "
                         f"degraded {_num(r.degraded_bacc_delta)} pp; reliability AUROC {_num(r.rel_auroc_seen_delta, 3)} [T10d]")

    def eff():
        T9 = rd("T9_latency.csv")
        if T9 is not None and "V4" in set(T9.model):
            r = T9.set_index("model").loc["V4"]
            L.append(f"- V4: {int(r.params):,} parameters, {_num(r.get('gflops_per_window'), 2)} GFLOPs per window; CPU "
                     f"{_num(r.get('cpu_ms_per_window_b1'))} ms per window (stride 248 ms); GPU "
                     f"{_num(r.get('ms_per_window_gpu_median'), 3)} ms per window; training "
                     f"{_num(r.get('train_seconds_median', np.nan) / 60, 1)} min per fit [T9]")

    sec("RQ1 - intent for unseen users (C6)", rq1)
    sec("RQ2 - evolving intent (C7)", rq2)
    sec("RQ3 - which sensor degraded, how much, without suppressing the others (C2, C3)", rq3)
    sec("RQ4 - sensor problem vs intent uncertainty, calibrated under both (C1, C4, C8)", rq4)
    sec("RQ5 - contribution, learned dependence, new-user adaptation (C5, C10, C12)", rq5)
    sec("Real-time cost (C9)", eff)
    (out / "paper_numbers.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.OUT_ROOT), help="fits folder (default: config.py)")
    ap.add_argument("--out", default=None, help="results folder (default: config.py)")
    ap.add_argument("--exclude-models", default="",
                    help="comma list of models left out of every table, test, ranking and figure, e.g. TMC_CT")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else C.RESULTS_ROOT
    (out / "tables").mkdir(parents=True, exist_ok=True)
    EXCLUDE.update(m.strip() for m in args.exclude_models.split(",") if m.strip())
    for lst in (PRIMARY, CT_BASELINES):            # in place: every section reads these lists
        lst[:] = [m for m in lst if m not in EXCLUDE]
    (out / "excluded_models.txt").write_text(
        ("models left out of this analysis: " + ", ".join(sorted(EXCLUDE))) if EXCLUDE else "no model excluded")
    if EXCLUDE:
        print(f"excluding models: {sorted(EXCLUDE)}", flush=True)
    R = Results(root)
    print(f"fits: {len(R.m)} | models: {R.models} | subjects: {R.m.subject.nunique()}")
    notes = integrity(R, out)
    for n in notes:
        print("INTEGRITY:", n)
    V: Dict[str, Tuple[bool, str]] = {}
    failures: List[str] = []

    def run(name, fn, *a):
        """One section; a crash is recorded (analysis_errors.txt) and the remaining sections still run."""
        import traceback
        t0 = time.time()
        try:
            res = fn(*a)
            print(f"[{name}] done ({time.time() - t0:.0f}s)", flush=True)
            return res
        except Exception:
            tb = traceback.format_exc()
            print(f"[{name}] FAILED\n{tb}", flush=True)
            failures.append(f"== {name} ==\n{tb}")
            return pd.DataFrame()

    run("C0 dataset", c0_dataset, R, out)
    run("C16 setup tables", c16_setup_tables, R, out)
    run("C6 main comparison", c6_main, R, out, V)
    run("C6b all conditions", c6b_conditions, R, out)
    run("C6c per class", c6c_per_class, R, out)
    lr = run("C2 raw-feature LR", raw_lr_scores, R)
    lr = lr if isinstance(lr, dict) else {}
    T3 = run("C2/C3 reliability", c2_c3_reliability, R, out, V, lr)
    T4 = run("C4 separation", c4_separation, R, out, V, lr)
    run("C1 selectivity", c1_selectivity, R, out)
    run("C5 fallback", c5_fallback, R, out, V)
    run("C7 evolving intent", c7_evolving, R, out, V)
    run("C7b temporal (all models)", c7b_temporal, R, out)
    run("C7c replay clean vs gaze loss", c7c_replay_degraded, R, out)
    run("C8 calibration", c8_calibration, R, out, V)
    run("C11a external", c3b_external, R, out, V)
    run("C9 latency", c9_latency, R, out, V)
    run("C2-C7 ablations", c_ablations, R, out, T3, T4)
    run("C10 transfer", c10_transfer, R, out, V)
    run("C11 new-subject outputs", c11_new_subject_outputs, R, out)
    run("C12 modality contribution", c12_contribution, R, out)
    run("C13 real ET loss", c13_real_lowET, R, out)
    run("C14 negative control", c14_negctrl, R, out)
    run("C15 seed variance", c15_seeds, R, out)
    (out / "analysis_errors.txt").write_text("\n\n".join(failures) if failures else "no section failed")
    order = ["SC1", "SC2", "SC3", "SC4", "SC5", "SC6", "SC7", "SC8", "SC9", "SC10", "SC11"]
    lines = ["Pre-declared success criteria SC1-SC11", "=" * 60]
    if notes:
        lines += ["WARNING: integrity notes present - see integrity.txt", ""]
    if failures:
        lines += [f"WARNING: {len(failures)} analysis section(s) failed - see analysis_errors.txt", ""]
    vrows = []
    for k in order:
        if k in V:
            ok, msg = V[k]
            lines.append(f"{k}: {'PASS' if ok else 'FAIL'} - {msg}")
            vrows.append({"criterion": k, "verdict": "PASS" if ok else "FAIL", "evidence": msg})
        else:
            lines.append(f"{k}: NOT EVALUATED (inputs missing)")
            vrows.append({"criterion": k, "verdict": "NOT EVALUATED", "evidence": ""})
    (out / "verdicts_v4.txt").write_text("\n".join(lines))
    pd.DataFrame(vrows).to_csv(out / "verdicts_v4.csv", index=False)
    run("paper numbers", write_paper_numbers, R, out, V, notes)
    print("\n".join(lines))
    print(f"\nwritten to {out}  (headline numbers by research question: paper_numbers.md)")


if __name__ == "__main__":
    main()
