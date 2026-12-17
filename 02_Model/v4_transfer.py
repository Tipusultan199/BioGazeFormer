"""
STEP 5b — transfer learning to a NEW subject: few-shot adaptation + label-free reliability calibration.

Two settings, both strictly trial-disjoint (no window of a calibration trial is ever tested):

  loso      Each LOSO test subject plays the "new user". Source model = that fold's V4, which never saw
            the subject. Calibration trials come from the pre-registered Phase-3 multi-draw splits
            (2 / 5 / 8 trials per class, 6 random draws); the subject's remaining trials are the test set.
  external  The 8 unseen participants (Sub-1, 10, 11, 12, 15, 34, 35, 37; Sub-13 and Sub-38 excluded by
            design). Sources = the V4 model of every fold; calibration = the participant's 'calibration'
            split (5 trials per class), test = its 'adaptation_test' split. Adapted sources are averaged.

Arms
  zero_shot       no adaptation (the deployment default)
  temperature     one scalar fitted on the calibration windows: changes confidence, never the class
  rel_label_free  uses NO labels: the reliability head's quality inputs are re-standardized with the new
                  user's clean windows and only the reliability head is tuned against damage we create
                  ourselves (integrity targets). Practical: the user only has to wear the sensors.
  heads           the four evidence heads (EEG, EMG, ET, joint) fine-tuned with the labeled calibration trials
  fusion          the fusion stage: evidence heads + the joint anchor transformer (encoders and reliability frozen)
  full            every parameter fine-tuned with the labeled calibration trials
The label-using arms form a capacity ladder (heads < fusion < full) to test whether the capacity that can be
adapted without overfitting grows with the calibration budget.
The label-using arms keep the full V4 objective (paired corruption + integrity loss), so robustness and
the meaning of reliability are not traded away during personalization.

Outputs
  <OUT_ROOT>/_transfer/loso/fold_XXX.csv       one row per (K, draw, arm, scenario)
  <OUT_ROOT>/_transfer/external/sub_XX.csv     one row per (arm, scenario, window set)

    python v4_transfer.py --mode loso --array-index $SLURM_ARRAY_TASK_ID      # one fold per array task
    python v4_transfer.py --mode external                                     # the 8 unseen participants
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, f1_score

import v4_common as C
import v4_degrade as D
import v4_models as Mo
import v4_train as TR

ARMS = ("zero_shot", "temperature", "rel_label_free", "heads", "fusion", "full")
EVAL_SC = ("S0", "ET_INVALID75", "EMG_ATTEN25", "EEG_SNR0", "S3", "ET_GAZEOFF3", "EMG_DRIFT2", "EEG_SPIKE2")
SEEN_REL_SC = ("ET_INVALID75", "EMG_ATTEN25", "EEG_SNR0")
HELDOUT_REL_SC = ("ET_GAZEOFF3", "EMG_DRIFT2", "EEG_SPIKE2")
BUDGETS = (2, 5, 8)


@dataclass(frozen=True)
class AdaptCfg:
    epochs: int = 20
    lr: float = 1e-4
    wd: float = 1e-4
    batch: int = 64


ACFG = AdaptCfg()


def _splits_path() -> Path:
    v = os.environ.get("CALIB_SPLITS", "").strip()
    return Path(v) if v else C.CALIB_SPLITS


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64) - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t):
        p = softmax(logits / t)
        return -np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def scenario_metrics(task_logits, y, T=1.0, r=None, r_clean=None, sc="S0") -> Dict[str, float]:
    p = softmax(task_logits / T)
    pred = p.argmax(1)
    out = {"bacc": float(balanced_accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=list(range(6)), zero_division=0)),
           "ece": float(C.expected_calibration_error(p, y))}
    if r is not None:
        for j, m in enumerate(C.MODALITIES):
            out[f"mean_r_{m}"] = float(r[:, j].mean())
        mods = D.SPECS[sc]["mods"]
        if r_clean is not None and sc != "S0" and len(mods) == 1 and D.SPECS[sc]["split"] != "removal":
            mi = mods[0]
            out["rel_auroc"] = auroc(-r[:, mi], -r_clean[:, mi])
    return out


def subset(st: C.WindowStore, idx: np.ndarray) -> C.WindowStore:
    return C.subset_store(st, np.asarray(idx))


def degraded_sets(st: C.WindowStore, seed_key: int, stats) -> Dict[str, tuple]:
    ctx = D.make_context(stats, "cpu", realmask=None)
    return {sc: D.degrade_set(st.X, st.M, sc, seed_key, ctx, meta=None) for sc in EVAL_SC}


def predict_all(model, sets: Dict[str, tuple], st: C.WindowStore, device) -> Dict[str, tuple]:
    out = {}
    for sc, (Xd, Md, _, _) in sets.items():
        A, T, DG = TR.predict(model, Xd, Md, st.y_action, st.y_task, device, want_diag=True)
        out[sc] = (T, DG.get("r"))
    return out


# ---------------------------------------------------------------------------
# adaptation
# ---------------------------------------------------------------------------
def adapt(src: torch.nn.Module, arm: str, cal: C.WindowStore, stats, bank, device, seed: int,
          cfg: Optional[AdaptCfg] = None) -> torch.nn.Module:
    cfg = cfg or ACFG               # read the module setting at CALL time (a default argument would freeze it)
    m = copy.deepcopy(src).to(device)
    if arm == "rel_label_free":
        with torch.no_grad():
            Q = torch.cat([Mo.all_quality(C.batch_from(cal, bi, device)).float()
                           for bi in C.iter_index_batches(np.arange(len(cal)), 512, False)])
        m.set_quality_norm(Q.mean(0), Q.std(0))
        params = list(m.reliability_parameters())
    elif arm == "heads":
        params = list(m.uni_heads.parameters()) + list(m.joint_heads.parameters())
    elif arm == "fusion":
        params = list(m.uni_heads.parameters()) + list(m.joint_heads.parameters()) + list(m.joint.parameters())
    elif arm == "full":
        params = list(m.parameters())
    else:
        raise ValueError(arm)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.wd)
    pool = tuple(s for s in D.TRAIN_POOL_FULL if s != "ET_REALMASK" or (bank is not None and len(bank)))
    ctx = D.make_context(stats, device, realmask=bank)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    wt = C.class_weights(cal.y_task, 6, device)
    wa = C.class_weights(cal.y_action, 2, device)
    idx = np.arange(len(cal))
    for epoch in range(cfg.epochs):
        m.train()
        for bidx in C.iter_index_batches(idx, cfg.batch, True, rng):
            b = C.batch_from(cal, bidx, device)
            opt.zero_grad(set_to_none=True)
            if arm == "rel_label_free":           # no labels touched: clean view target 1, damaged view target r*
                out = m(b)
                sc = pool[int(rng.integers(len(pool)))]
                bc, tgt = D.apply(b, sc, gen, ctx)
                oc = m(bc)
                loss = TR.rel_integrity_loss(out["reliability"], out["present"], oc["reliability"], oc["present"],
                                             tgt, TR.affected_matrix(sc, len(bidx), device))
            else:                                  # full V4 objective; KL already fully annealed in the source
                loss, _ = TR.training_loss("V4", m, b, wt, wa, 10_000, pool, gen, ctx, rng, TR.CFG, amp=False)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss while adapting ({arm})")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    m.eval()
    return m


def run_arms(src, cal: C.WindowStore, test: C.WindowStore, sets, stats, bank, device, seed) -> Dict[str, dict]:
    """Return {arm: {scenario: (task_logits, r, T)}} for every arm."""
    res = {}
    base = predict_all(src, sets, test, device)
    res["zero_shot"] = {sc: (v[0], v[1], 1.0) for sc, v in base.items()}
    _, cal_logits, _ = TR.predict(src, cal.X, cal.M, cal.y_action, cal.y_task, device, want_diag=False)  # (action, task, diag)
    T = fit_temperature(cal_logits, cal.y_task)
    res["temperature"] = {sc: (v[0], v[1], T) for sc, v in base.items()}
    for arm in ("rel_label_free", "heads", "fusion", "full"):
        m = adapt(src, arm, cal, stats, bank, device, seed)
        pa = predict_all(m, sets, test, device)
        res[arm] = {sc: (v[0], v[1], 1.0) for sc, v in pa.items()}
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


def rows_from(res, y, meta_cols: Dict) -> List[Dict]:
    rows = []
    for arm, per in res.items():
        r_clean = per["S0"][1]
        for sc, (logit, r, T) in per.items():
            row = dict(meta_cols)
            row.update({"arm": arm, "scenario": sc, "T": T})
            row.update(scenario_metrics(logit, y, T=T, r=r, r_clean=r_clean, sc=sc))
            rows.append(row)
    return rows


SRC_ROOT = C.OUT_ROOT     # where the trained V4 fits live (overridable with --root)


def load_source(fold: int, seed: int, dims, device) -> Optional[torch.nn.Module]:
    p = C.fit_dir("V4", fold, seed, SRC_ROOT) / "model.pt"
    if not p.exists():
        return None
    m = TR.build_model("V4", dims).to(device)
    m.load_state_dict(torch.load(p, map_location=device))
    m.eval()
    return m


# ---------------------------------------------------------------------------
# LOSO mode
# ---------------------------------------------------------------------------
def run_loso(fold: int, seeds: List[int], budgets: List[int], repeats: Optional[int], device, out_dir: Path) -> None:
    out = out_dir / "loso" / f"fold_{fold:03d}.csv"
    if out.exists():
        print(f"[skip] {out} exists")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    dims = C.get_dims()
    sm = C.load_split_map()
    ids = sm[(sm.fold_id == fold) & (sm.split == "test")].window_id.unique()
    st = C.load_main_store(sm, dims, window_ids=ids, verbose=False)
    stats = C.load_fold_stats(fold, dims)
    st.normalize(stats, f"fold{fold}")
    subj = int(st.meta.subject_id.iloc[0])
    sp = _splits_path()
    if not sp.exists():
        raise FileNotFoundError(f"calibration splits not found: {sp} (set CALIB_SPLITS)")
    splits = pd.read_csv(sp)
    splits = splits[splits.fold_id == fold]
    bank_all = C.load_realmask_bank()
    bank = None if bank_all is None else bank_all[0][bank_all[1] != subj]
    tk = st.meta.trial_key.astype(str).to_numpy()
    rows, t0 = [], time.time()
    for seed in seeds:
        src = load_source(fold, seed, dims, device)
        if src is None:
            print(f"[warn] no V4 model for fold {fold} seed {seed}")
            continue
        for K in budgets:
            reps = sorted(splits[splits.K == K].repeat_id.unique())
            if repeats:
                reps = reps[:repeats]
            for rep in reps:
                g = splits[(splits.K == K) & (splits.repeat_id == rep)]
                cal_keys = set(g[g.calib_role == "calibration"].trial_key.astype(str))
                test_keys = set(g[g.calib_role == "postcal_test"].trial_key.astype(str))
                ci = np.where(np.isin(tk, list(cal_keys)))[0]
                ti = np.where(np.isin(tk, list(test_keys)))[0]
                if len(ci) == 0 or len(ti) == 0:
                    continue
                assert not (set(tk[ci]) & set(tk[ti])), "calibration and test trials overlap"
                cal, test = subset(st, ci), subset(st, ti)
                sets = degraded_sets(test, C.stable_seed("transfer", fold, K, rep) % 10_000_000, stats)
                res = run_arms(src, cal, test, sets, stats, bank, device, seed=C.stable_seed(fold, seed, K, rep))
                rows += rows_from(res, test.y_task, {"mode": "loso", "fold": fold, "subject": subj, "src_seed": seed,
                                                     "K": K, "repeat": int(rep), "n_cal_trials": len(cal_keys),
                                                     "n_cal_windows": len(ci), "n_test_windows": len(ti)})
                print(f"[fold {fold}] seed {seed} K={K} draw {rep}: {len(ci)} cal / {len(ti)} test windows "
                      f"| {time.time() - t0:.0f}s", flush=True)
    if not rows:      # never write an empty file: it would mark this fold as done
        raise SystemExit(f"[fold {fold}] no V4 source model under {SRC_ROOT} - run the training first")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


# ---------------------------------------------------------------------------
# external mode (the 8 unseen participants)
# ---------------------------------------------------------------------------
def run_external(subjects: List[int], seed: int, ext_root: Path, device, out_dir: Path) -> None:
    import v4_external as EX
    dims = C.get_dims()
    raw = EX.load_external(ext_root, dims, subjects)
    folds = C.all_folds(C.load_split_map())
    bank_all = C.load_realmask_bank()
    bank = None if bank_all is None else bank_all[0]
    for subj in subjects:
        out = out_dir / "external" / f"sub_{subj:02d}.csv"
        if out.exists():
            print(f"[skip] {out} exists")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        rsub = raw.meta.subject_id.to_numpy() == subj
        split = raw.meta["split"].astype(str).to_numpy()
        ci = np.where(rsub & (split == "calibration"))[0]
        ti = np.where(rsub & (np.char.find(split.astype(str), "test") >= 0))[0]
        if len(ci) == 0 or len(ti) == 0:
            print(f"[warn] Sub-{subj}: missing calibration or test windows")
            continue
        acc: Dict[str, Dict[str, list]] = {}
        n_src, t0 = 0, time.time()
        for f in folds:
            src = load_source(f, seed, dims, device)
            if src is None:
                continue
            stats = C.load_fold_stats(f, dims)
            st = subset(raw, np.concatenate([ci, ti]))
            st.normalized_with = None
            for m in C.MODALITIES:                      # raw -> this source's training-fold z-scores
                x = (st.X[m] - stats[m]["mean"][None, None, :]) / stats[m]["std"][None, None, :]
                st.X[m] = (np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) * st.M[m]).astype(np.float32)
            st.normalized_with = f"fold{f}"
            cal, test = subset(st, np.arange(len(ci))), subset(st, np.arange(len(ci), len(ci) + len(ti)))
            sets = degraded_sets(test, C.stable_seed("transfer_ext", subj) % 10_000_000, stats)
            res = run_arms(src, cal, test, sets, stats, bank, device, seed=C.stable_seed(subj, f, seed))
            for arm, per in res.items():
                for sc, (logit, r, T) in per.items():
                    d = acc.setdefault(arm, {}).setdefault(sc, [])
                    d.append((softmax(logit / T), r))
            n_src += 1
            print(f"[Sub-{subj}] source fold {f} adapted | {time.time() - t0:.0f}s", flush=True)
        if n_src == 0:
            print(f"[warn] no V4 source models found under {C.OUT_ROOT}")
            continue
        y = raw.y_task[ti]
        frac = raw.meta.active_frac.to_numpy()[ti] if "active_frac" in raw.meta else np.zeros(len(ti))
        pure = (frac <= 0.10) | (frac >= 0.90)
        rows = []
        for arm, per in acc.items():
            P0 = np.mean([p for p, _ in per["S0"]], axis=0)
            R0 = np.mean([r for _, r in per["S0"]], axis=0)
            for sc, lst in per.items():
                P = np.mean([p for p, _ in lst], axis=0)
                Rm = np.mean([r for _, r in lst], axis=0)
                for wset, sel in (("scored", np.ones(len(y), bool)), ("pure", pure)):
                    met = scenario_metrics(np.log(P[sel].clip(1e-12)), y[sel], r=Rm[sel], r_clean=R0[sel], sc=sc)
                    rows.append({"mode": "external", "subject": subj, "arm": arm, "scenario": sc, "window_set": wset,
                                 "n_sources": n_src, "n_cal_windows": len(ci), "n_test_windows": int(sel.sum()), **met})
        pd.DataFrame(rows).to_csv(out, index=False)
        print("wrote", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("loso", "external"), required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--array-index", type=int, default=None)
    ap.add_argument("--seeds", default="42", help="source V4 seeds (loso)")
    ap.add_argument("--budgets", default="2,5,8", help="calibration trials per class (loso)")
    ap.add_argument("--repeats", type=int, default=None, help="limit draws per budget (default: all 6)")
    ap.add_argument("--subjects", default="1,10,11,12,15,34,35,37")
    ap.add_argument("--external", default=str(C.EXTERNAL_ROOT))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--scenarios", default=None, help="quick test only: comma list replacing the evaluation conditions")
    ap.add_argument("--device", default=None)
    ap.add_argument("--root", default=None, help="results folder with the trained V4 fits (default V4_OUT_ROOT)")
    ap.add_argument("--out", default=None, help="default <root>/_transfer")
    args = ap.parse_args()
    global ACFG, SRC_ROOT, EVAL_SC
    if args.epochs:
        ACFG = replace(ACFG, epochs=args.epochs)
    if args.root:
        SRC_ROOT = Path(args.root)
    if args.scenarios:
        EVAL_SC = tuple(x.strip() for x in args.scenarios.split(",") if x.strip())
        assert EVAL_SC[0] == "S0" and all(x in D.SPECS for x in EVAL_SC), "scenarios must start with S0"
    device = torch.device(args.device) if args.device else C.device_auto()
    out_dir = Path(args.out) if args.out else SRC_ROOT / "_transfer"
    if args.mode == "loso":
        folds = C.all_folds(C.load_split_map())
        fold_list = [folds[args.array_index]] if args.array_index is not None else (
            [args.fold] if args.fold is not None else folds)
        for f in fold_list:
            run_loso(f, [int(s) for s in args.seeds.split(",")], [int(k) for k in args.budgets.split(",")],
                     args.repeats, device, out_dir)
    else:
        if not args.external or not Path(args.external).exists():
            raise SystemExit("external windows not found: set EXTERNAL_ROOT in config.py or pass --external")
        run_external([int(s) for s in args.subjects.split(",")], int(args.seeds.split(",")[0]),
                     Path(args.external), device, out_dir)


if __name__ == "__main__":
    main()
