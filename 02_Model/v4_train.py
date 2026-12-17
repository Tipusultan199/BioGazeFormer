"""
STEP 4 — train and evaluate every model for ONE fold (one SLURM array task per fold).

    python v4_train.py --array-index $SLURM_ARRAY_TASK_ID            # fold = sorted folds[i]
    python v4_train.py --fold 3 --group proposed                      # one fold, one group
    python v4_train.py --fold 3 --models V4,MeanFusion_CT --seeds 42  # explicit
    python v4_train.py --list                                         # show the registry
    python v4_train.py --fold 1 --smoke --allow-missing-extra         # 2-minute local test

For every (model, seed) the job trains with the shared protocol (AdamW 3e-4,
one-cycle, <=40 epochs, patience 8, batch 128, class weights, clean validation
subject for checkpoint selection), then evaluates the held-out subject on
  * the main test windows under every scenario in v4_degrade.EVAL_MAIN, and
  * the extra windows (transition + real low-ET) under v4_degrade.EVAL_EXTRA,
and writes OUT_ROOT/<model>/fold_XXX_seedYY/{logits.npz, diag.npz, metrics.csv,
history.csv, model.pt, DONE}. Finished fits are skipped, so a job killed by the
wall-time limit can simply be resubmitted.

Model-independent per-window information (quality features, integrity targets,
desync flags) is written once per fold to OUT_ROOT/_fold_quality/fold_XXX.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import v4_common as C
import v4_degrade as D
import v4_models as Mo

SEEDS5 = (42, 43, 44, 45, 46)
SEEDS3 = (42, 43, 44)


@dataclass(frozen=True)
class TrainCfg:
    epochs: int = 40
    batch: int = 128
    lr: float = 3e-4
    wd: float = 1e-4
    warmup: float = 0.05
    clip: float = 1.0
    patience: int = 8
    amp: bool = True
    w_action: float = 0.30
    w_task: float = 0.70
    eval_batch: int = 256
    # V4
    lam_corr: float = 0.50
    lam_uni: float = 0.30
    lam_joint: float = 0.15
    lam_guard: float = 0.20
    lam_rel: float = 0.50
    rel_lr_mult: float = 3.0          # the small reliability head learns only from its own target
    lam_kl: float = 0.02
    kl_anneal_epochs: int = 10
    # ranking-loss ablation (V4_HingeRel): the ranking loss of the earlier pipeline, same values
    hinge_rank: float = 0.05
    hinge_cons: float = 0.02
    hinge_margin: float = 0.10


CFG = TrainCfg()

# ---------------------------------------------------------------------------
# Registry (frozen before any test result is seen)
# ---------------------------------------------------------------------------
ALL3 = ("EEG", "EMG", "ET")
REGISTRY: Dict[str, Dict[str, Any]] = {
    "V4": dict(kind="v4", spec=Mo.V4_VARIANTS["V4"], group="proposed", seeds=SEEDS5, pool="full"),
    **{k: dict(kind="v4", spec=s, group="ablation", seeds=SEEDS3, pool=s.pool)
       for k, s in Mo.V4_VARIANTS.items() if k != "V4"},
    "TMC_CT": dict(kind="tmc", group="baseline", seeds=SEEDS5, pool="full"),
    "MeanFusion_CT": dict(kind="base", fusion="mean", mods=ALL3, group="baseline", seeds=SEEDS5, pool="full"),
    "LateFusion_CT": dict(kind="base", fusion="late", mods=ALL3, group="baseline", seeds=SEEDS5, pool="full"),
    "GatedFusion_CT": dict(kind="base", fusion="gated", mods=ALL3, group="baseline", seeds=SEEDS5, pool="full"),
    "EarlyFusion_CT": dict(kind="base", fusion="early", mods=ALL3, group="baseline", seeds=SEEDS5, pool="full"),
    "EMG_ET_CT": dict(kind="base", fusion="concat", mods=("EMG", "ET"), group="baseline", seeds=SEEDS5, pool="full"),
    # Same V4 network trained WITHOUT the transition windows (protocol of the earlier paper): isolates what
    # mixture-target training on changing intent contributes.
    "V4_NoTrans": dict(kind="v4", spec=Mo.V4Spec("V4_NoTrans"), group="ablation", seeds=SEEDS3, pool="full",
                       transitions=False),
    # Clean-trained concat references: all 7 non-empty sensor subsets under one architecture
    # (exact Shapley values; trained-without-a-sensor vs losing it at test time).
    "Concat3_Clean": dict(kind="base", fusion="concat", mods=ALL3, group="reference", seeds=SEEDS5, pool=None),
    "EEG_EMG_Clean": dict(kind="base", fusion="concat", mods=("EEG", "EMG"), group="reference", seeds=SEEDS5, pool=None),
    "EEG_ET_Clean": dict(kind="base", fusion="concat", mods=("EEG", "ET"), group="reference", seeds=SEEDS5, pool=None),
    "EMG_ET_Clean": dict(kind="base", fusion="concat", mods=("EMG", "ET"), group="reference", seeds=SEEDS5, pool=None),
    "EEG_Clean": dict(kind="base", fusion="concat", mods=("EEG",), group="reference", seeds=SEEDS5, pool=None),
    "EMG_Clean": dict(kind="base", fusion="concat", mods=("EMG",), group="reference", seeds=SEEDS5, pool=None),
    "ET_Clean": dict(kind="base", fusion="concat", mods=("ET",), group="reference", seeds=SEEDS5, pool=None),
}
GROUPS = ("proposed", "ablation", "baseline", "reference")


def build_model(name: str, dims: Dict[str, int]) -> torch.nn.Module:
    r = REGISTRY[name]
    if r["kind"] == "v4":
        return Mo.BioGazeFormerV4(dims, r["spec"])
    if r["kind"] == "tmc":
        return Mo.TMC(dims)
    return Mo.build_baseline(r["fusion"], r["mods"], dims)


def has_diag(name: str) -> bool:
    return REGISTRY[name]["kind"] in ("v4", "tmc")


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def soft_targets(b):
    """Mixture targets: (1-a) REST + a * cued task. For pure windows (a in {0,1}) this is the usual one-hot."""
    a = b["a"].float().clamp(0.0, 1.0)
    k = b["ktask"].long().clamp(0, 5)
    tt = torch.zeros(a.shape[0], 6, device=a.device)
    tt[:, 0] = 1.0 - a
    tt.scatter_add_(1, k[:, None], a[:, None])
    return tt, torch.stack([1.0 - a, a], dim=1)


def pure_mask(b):
    a = b["a"].float()
    return ((a <= 0.1) | (a >= 0.9)).float()


def cls_per(out_task, out_action, b, wt, wa, cfg=CFG):
    """Class-weighted cross-entropy with (possibly soft) targets; identical to hard CE on pure windows."""
    tt, ta = soft_targets(b)
    return (cfg.w_task * F.cross_entropy(out_task.float(), tt, weight=wt, reduction="none")
            + cfg.w_action * F.cross_entropy(out_action.float(), ta, weight=wa, reduction="none"))


def kl_term(alpha, b, extra_mask=None):
    """Misleading-evidence KL on pure windows only (a mixture window legitimately carries two intents)."""
    y = soft_targets(b)[0].argmax(1)
    m = pure_mask(b) * (extra_mask if extra_mask is not None else 1.0)
    return (Mo.kl_misleading(alpha.float(), y) * m).sum() / m.sum().clamp_min(1.0)


def edl_soft(alpha, t, w):
    """EDL digamma loss with (soft) targets: sum_k w_k t_k (psi(S) - psi(alpha_k))."""
    S = alpha.sum(-1, keepdim=True)
    return ((torch.digamma(S) - torch.digamma(alpha)) * t * w[None, :]).sum(-1)


def v4_terms(out, b, wt, wa, model_spec: Mo.V4Spec, kl_w: float, cfg=CFG):
    """Classification-side terms for one view of V4 (fused + unimodal + KL)."""
    lf = cls_per(out["task"], out["action"], b, wt, wa)
    loss = lf.mean()
    if model_spec.use_unimodal:
        uni_l, cnt = 0.0, 0.0
        for j, m in enumerate(C.MODALITIES):
            pres = out["present"][:, j]
            la_t = torch.log(Mo.evidence_exp(out["uni"][m]["task"]) + 1.0)
            la_a = torch.log(Mo.evidence_exp(out["uni"][m]["action"]) + 1.0)
            per = cls_per(la_t, la_a, b, wt, wa) * pres
            uni_l = uni_l + per.sum() / pres.sum().clamp_min(1.0)
            cnt = cnt + 1.0
            if kl_w > 0:
                al = Mo.evidence_exp(out["uni"][m]["task"]) + 1.0
                uni_l = uni_l + kl_w * kl_term(al, b, extra_mask=pres)
        loss = loss + cfg.lam_uni * uni_l / max(cnt, 1.0)
    if kl_w > 0:
        loss = loss + kl_w * kl_term(out["alpha_task"], b)
    return loss, lf


def _bce(r, target):
    return F.binary_cross_entropy(r.float().clamp(1e-5, 1 - 1e-5), target.float().clamp(0, 1), reduction="none")


def rel_integrity_loss(r_clean, pres_clean, r_corr=None, pres_corr=None, target=None, affected=None):
    """Balanced integrity loss: 50 % on sensors that should be trusted (target 1), 50 % on damaged sensors.

    Without balancing about 5 of 6 targets are 1 and the head can sit at a constant ~0.9.
    Absent sensors are excluded (their r is fixed to 0 by construction).
    """
    trusted = [(_bce(r_clean, torch.ones_like(r_clean)) * pres_clean).sum()]
    n_trusted = [pres_clean.sum()]
    if r_corr is None:
        return trusted[0] / n_trusted[0].clamp_min(1.0)
    unaff = (1.0 - affected) * pres_corr
    aff = affected * pres_corr
    trusted.append((_bce(r_corr, torch.ones_like(r_corr)) * unaff).sum())
    n_trusted.append(unaff.sum())
    l_trusted = sum(trusted) / sum(n_trusted).clamp_min(1.0)
    if aff.sum() <= 0:
        return l_trusted
    l_damaged = (_bce(r_corr, target) * aff).sum() / aff.sum()
    return 0.5 * l_trusted + 0.5 * l_damaged


def rel_hinge(r_clean, r_corr, affected, margin):
    rank = (F.relu(margin - r_clean + r_corr) * affected).sum() / affected.sum().clamp_min(1.0)
    un = 1.0 - affected
    cons = ((r_clean - r_corr).abs() * un).sum() / un.sum().clamp_min(1.0)
    return rank, cons


def affected_matrix(sc: str, B: int, device):
    v = torch.zeros((B, 3), device=device)
    for i in D.affected(sc):
        v[:, i] = 1.0
    return v


def training_loss(name, model, b, wt, wa, epoch, pool, gen, ctx, rng, cfg=CFG, amp=False):
    r = REGISTRY[name]
    kind = r["kind"]
    dev = b["X_EEG"].device
    with torch.autocast(device_type=dev.type, enabled=amp):
        out = model(b)
    parts: Dict[str, float] = {}
    sc = bc = tgt = oc = None
    if pool:
        sc = pool[int(rng.integers(len(pool)))]
        bc, tgt = D.apply(b, sc, gen, ctx)
        with torch.autocast(device_type=dev.type, enabled=amp):
            oc = model(bc)

    if kind == "base":
        loss = cls_per(out["task"], out["action"], b, wt, wa).mean()
        if oc is not None:
            loss = loss + cfg.lam_corr * cls_per(oc["task"], oc["action"], bc, wt, wa).mean()
        return loss, parts

    if kind == "tmc":
        kl_w = min(1.0, epoch / cfg.kl_anneal_epochs)

        def tmc_view_loss(o, bb):
            tt, ta = soft_targets(bb)
            pm = pure_mask(bb)
            y_t, y_a = tt.argmax(1), ta.argmax(1)
            tot = (edl_soft(o["alpha_task"], tt, wt) * cfg.w_task + edl_soft(o["alpha_action"], ta, wa) * cfg.w_action).mean()
            tot = tot + kl_w * (cfg.w_task * (Mo.kl_misleading(o["alpha_task"], y_t) * pm).sum()
                                + cfg.w_action * (Mo.kl_misleading(o["alpha_action"], y_a) * pm).sum()) / pm.sum().clamp_min(1.0)
            for j in range(3):
                pres = o["present"][:, j]
                per = (edl_soft(o["view_alpha_task"][j], tt, wt) * cfg.w_task
                       + edl_soft(o["view_alpha_action"][j], ta, wa) * cfg.w_action) * pres
                klv = Mo.kl_misleading(o["view_alpha_task"][j], y_t) * pres * pm
                tot = tot + per.sum() / pres.sum().clamp_min(1.0) + kl_w * cfg.w_task * klv.sum() / (pres * pm).sum().clamp_min(1.0)
            return tot
        loss = tmc_view_loss(out, b)
        if oc is not None:
            loss = loss + cfg.lam_corr * tmc_view_loss(oc, bc)
        return loss, parts

    # ---- V4 ----
    spec: Mo.V4Spec = r["spec"]
    kl_w = cfg.lam_kl * min(1.0, epoch / cfg.kl_anneal_epochs)
    loss, lf = v4_terms(out, b, wt, wa, spec, kl_w)
    lj = cls_per(torch.log(Mo.evidence_exp(out["joint_task"]) + 1.0),
                 torch.log(Mo.evidence_exp(out["joint_action"]) + 1.0), b, wt, wa)
    loss = loss + cfg.lam_joint * lj.mean() + cfg.lam_guard * F.relu(lf - lj.detach()).mean()
    if spec.rel_loss == "integrity":
        if oc is None:
            loss = loss + cfg.lam_rel * rel_integrity_loss(out["reliability"], out["present"])
        else:
            loss = loss + cfg.lam_rel * rel_integrity_loss(out["reliability"], out["present"], oc["reliability"],
                                                           oc["present"], tgt, affected_matrix(sc, len(b["y_task"]), dev))
    if oc is not None:
        lc, _ = v4_terms(oc, bc, wt, wa, spec, kl_w)
        loss = loss + cfg.lam_corr * lc
        if spec.rel_loss == "hinge":
            rk, cs = rel_hinge(out["reliability"], oc["reliability"], affected_matrix(sc, len(b["y_task"]), dev),
                               cfg.hinge_margin)
            loss = loss + cfg.hinge_rank * rk + cfg.hinge_cons * cs
    return loss, parts


# ---------------------------------------------------------------------------
# Data bundle for one fold
# ---------------------------------------------------------------------------
@dataclass
class FoldData:
    fold: int
    subjects: Dict[str, List[int]]
    store: C.WindowStore
    idx: Dict[str, np.ndarray]
    test_X: Dict[str, np.ndarray]
    test_M: Dict[str, np.ndarray]
    test_meta: pd.DataFrame
    extra: Optional[C.WindowStore]
    stats: Dict[str, Dict[str, np.ndarray]]
    bank_train: Optional[np.ndarray]
    bank_eval: Optional[np.ndarray]
    cache: Optional[Dict[Tuple[str, str], tuple]] = None   # degraded eval sets, identical for every model
    n_train_transitions: int = 0
    n_train_pure: int = 0          # idx["train"][:n_train_pure] = pure windows; the rest are transition windows

    def train_index(self, name: str) -> np.ndarray:
        """Training windows for one registry entry (pure only for models trained without transitions)."""
        if REGISTRY[name].get("transitions", True):
            return self.idx["train"]
        return self.idx["train"][: self.n_train_pure]

    def degraded(self, set_name: str, sc: str, ctx_eval):
        """(X', M', target, flags) for one evaluation set and scenario; computed once per fold job."""
        if self.cache is not None and (set_name, sc) in self.cache:
            return self.cache[(set_name, sc)]
        if set_name == "main":
            res = D.degrade_set(self.test_X, self.test_M, sc, self.fold, ctx_eval, meta=self.test_meta)
        else:
            res = D.degrade_set(self.extra.X, self.extra.M, sc, self.fold, ctx_eval, meta=None)
        if self.cache is not None:
            self.cache[(set_name, sc)] = res
        return res


def load_fold(fold: int, smoke: bool = False, limit_windows: Optional[int] = None,
              allow_missing_extra: bool = False, eval_cache: bool = True, train_transitions: bool = True) -> FoldData:
    sm = C.load_split_map()
    C.audit_folds(sm)
    dims = C.get_dims()
    C.check_et_schema()
    g = sm[sm.fold_id == fold]
    subs = C.fold_subjects(sm, fold)
    ids = {s: g[g.split == s].window_id.drop_duplicates().to_numpy() for s in ("train", "val", "test")}
    if smoke or limit_windows:
        lim = limit_windows or 600
        rng = np.random.default_rng(0)
        ids = {s: np.sort(rng.choice(v, size=min(len(v), lim if s == "train" else lim // 2), replace=False))
               for s, v in ids.items()}
    allids = np.concatenate([ids["train"], ids["val"], ids["test"]])
    print(f"[fold {fold}] subjects train={len(subs['train'])} val={subs['val']} test={subs['test']} | "
          f"windows train={len(ids['train'])} val={len(ids['val'])} test={len(ids['test'])}", flush=True)
    store = C.load_main_store(sm, dims, window_ids=allids)
    stats = C.load_fold_stats(fold, dims)
    store.normalize(stats, f"fold{fold}")
    idx = {s: store.index_of(v) for s, v in ids.items()}
    test_X = {m: store.X[m][idx["test"]] for m in C.MODALITIES}
    test_M = {m: store.M[m][idx["test"]] for m in C.MODALITIES}
    test_meta = store.meta.iloc[idx["test"]].reset_index(drop=True)
    extra = C.load_extra_store(dims, subjects=subs["test"])
    if extra is None and not allow_missing_extra:
        raise FileNotFoundError(f"extra windows not found under {C.EXTRA_ROOT}. Run v4_extra_windows.py first "
                                "(or pass --allow-missing-extra for a smoke test).")
    if extra is not None:
        if smoke:
            keep = np.sort(np.random.default_rng(0).choice(len(extra), size=min(len(extra), 200), replace=False))
            extra = C.subset_store(extra, keep)
        extra.normalize(stats, f"fold{fold}")
    n_trans = 0
    n_pure = len(idx["train"])
    if train_transitions:
        # Evolving intent: TRAINING subjects' rest<->action transition windows with mixture targets.
        # The held-out subject's transitions stay test-only; validation stays on pure windows.
        ex_tr = C.load_extra_store(dims, subjects=subs["train"])
        if ex_tr is None:
            if not allow_missing_extra:
                raise FileNotFoundError("transition windows for training not found (run v4_extra_windows.py)")
        else:
            keep = np.where(ex_tr.meta["kind"].to_numpy() == "transition")[0]
            if smoke or limit_windows:
                lim_t = (limit_windows or 600) // 2
                keep = np.sort(np.random.default_rng(1).choice(keep, size=min(len(keep), lim_t), replace=False))
            ex_tr = C.subset_store(ex_tr, keep)
            ex_tr.normalize(stats, f"fold{fold}")
            n0 = len(store)
            store = C.concat_stores(store, ex_tr)
            idx["train"] = np.concatenate([idx["train"], n0 + np.arange(len(ex_tr))])
            print(f"[fold {fold}] + {len(ex_tr)} training transition windows (soft targets)", flush=True)
            n_trans = len(ex_tr)
    bank = C.load_realmask_bank()
    bank_train = bank_eval = None
    if bank is not None:
        tm, bs = bank
        bank_train = tm[np.isin(bs, subs["train"])]
        bank_eval = tm[~np.isin(bs, subs["test"])]
    elif not allow_missing_extra:
        raise FileNotFoundError("et_realmask_bank.npz missing (written by v4_extra_windows.py)")
    return FoldData(fold, subs, store, idx, test_X, test_M, test_meta, extra, stats, bank_train, bank_eval,
                    cache={} if eval_cache else None, n_train_transitions=n_trans, n_train_pure=n_pure)


def pool_for(name: str, fd: FoldData) -> Tuple[str, ...]:
    p = REGISTRY[name]["pool"]
    if p is None:
        return ()
    pool = D.TRAIN_POOL_FULL if p == "full" else D.TRAIN_POOL_STD
    if fd.bank_train is None or len(fd.bank_train) == 0:
        pool = tuple(s for s in pool if s != "ET_REALMASK")
    return pool


def eval_scenarios(fd: FoldData) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    main = D.EVAL_MAIN
    if fd.bank_eval is None or len(fd.bank_eval) == 0:
        main = tuple(s for s in main if s != "ET_REALMASK")
    extra = D.EVAL_EXTRA if fd.extra is not None else ()
    return main, extra


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
KEEP_LOGIT_DIAG = {("main", "S0"), ("extra", "S0")} | {("main", f"ET_KEEP_{g}") for g in C.ET_GROUPS}


@torch.no_grad()
def predict(model, X, M, y_action, y_task, device, cfg=CFG, want_diag=True):
    model.eval()
    n = len(y_task)
    A, T, DG = [], [], {}
    for s in range(0, n, cfg.eval_batch):
        sl = slice(s, min(n, s + cfg.eval_batch))
        b = {}
        for m in C.MODALITIES:
            b[f"X_{m}"] = torch.from_numpy(np.ascontiguousarray(X[m][sl])).to(device).float()
            b[f"M_{m}"] = torch.from_numpy(np.ascontiguousarray(M[m][sl])).to(device).float()
        o = model(b, diagnostics=True) if want_diag else model(b)
        A.append(o["action"].float().cpu().numpy())
        T.append(o["task"].float().cpu().numpy())
        for k, v in (o.get("diag") or {}).items():
            DG.setdefault(k, []).append(v.float().cpu().numpy())
    return np.concatenate(A), np.concatenate(T), {k: np.concatenate(v) for k, v in DG.items()}


def ensure_fold_quality(fd: FoldData, ctx_eval, out_root: Path = C.OUT_ROOT) -> None:
    p = out_root / "_fold_quality" / f"fold_{fd.fold:03d}.npz"
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    main_sc, extra_sc = eval_scenarios(fd)
    store: Dict[str, np.ndarray] = {"main__window_id": fd.test_meta.window_id.to_numpy(np.int64)}
    if fd.extra is not None:
        store["extra__window_id"] = fd.extra.meta.window_id.to_numpy(np.int64)
    sets = [("main", main_sc)]
    if fd.extra is not None:
        sets.append(("extra", extra_sc))
    for set_name, scs in sets:
        for sc in scs:
            Xd, Md, tgt, flags = fd.degraded(set_name, sc, ctx_eval)
            q = []
            for s in range(0, len(Xd["EEG"]), 512):
                b = {f"X_{m}": torch.from_numpy(Xd[m][s:s + 512]).float() for m in C.MODALITIES}
                b.update({f"M_{m}": torch.from_numpy(Md[m][s:s + 512]).float() for m in C.MODALITIES})
                q.append(Mo.all_quality(b).numpy())
            store[f"{set_name}__{sc}__quality"] = np.concatenate(q).astype(np.float32)
            store[f"{set_name}__{sc}__target"] = tgt.astype(np.float32)
            store[f"{set_name}__{sc}__flag"] = flags.astype(np.uint8)
    tmp = p.parent / f"fold_{fd.fold:03d}.tmp.npz"
    np.savez_compressed(tmp, **store)
    tmp.replace(p)
    print(f"[fold {fd.fold}] wrote {p}", flush=True)


# ---------------------------------------------------------------------------
# One fit
# ---------------------------------------------------------------------------
def fit_model(name: str, seed: int, fd: FoldData, device, cfg=CFG, limit_batches: Optional[int] = None,
              train_idx: Optional[np.ndarray] = None) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Train one registry model on one fold; returns the best-validation model and training facts.

    train_idx overrides the registry's training windows (used only by the window/trial-split negative control).
    """
    dims = C.get_dims()
    C.set_seed(seed)
    model = build_model(name, dims).to(device)
    store, idx = fd.store, fd.idx
    tr_idx = fd.train_index(name) if train_idx is None else np.asarray(train_idx)
    wt = C.class_weights(store.y_task[tr_idx], 6, device)
    wa = C.class_weights(store.y_action[tr_idx], 2, device)
    pool = pool_for(name, fd)
    ctx = D.make_context(fd.stats, device, realmask=fd.bank_train)
    gen = torch.Generator(device=device)
    gen.manual_seed(C.stable_seed(name, fd.fold, seed, "train"))
    rng = np.random.default_rng(C.stable_seed(name, fd.fold, seed, "batches"))
    n_tr = len(tr_idx)
    steps = math.ceil(n_tr / cfg.batch)
    if limit_batches:
        steps = min(steps, limit_batches)
    total = max(8, steps * cfg.epochs)
    if hasattr(model, "set_quality_norm"):
        # Standardize the reliability head's quality inputs with CLEAN training windows (saved in model.pt).
        sub = np.sort(np.random.default_rng(C.stable_seed(name, fd.fold, seed, "qnorm")).choice(
            tr_idx, size=min(len(tr_idx), 4096), replace=False))
        with torch.no_grad():
            Q = torch.cat([Mo.all_quality(C.batch_from(store, bi, device)).float()
                           for bi in C.iter_index_batches(sub, 512, False)])
        model.set_quality_norm(Q.mean(0), Q.std(0))
    if hasattr(model, "reliability_parameters"):
        rel_ids = {id(p) for p in model.reliability_parameters()}
        groups = [{"params": [p for p in model.parameters() if id(p) not in rel_ids], "lr": cfg.lr},
                  {"params": [p for p in model.parameters() if id(p) in rel_ids], "lr": cfg.lr * cfg.rel_lr_mult}]
        max_lr = [cfg.lr, cfg.lr * cfg.rel_lr_mult]
    else:
        groups, max_lr = model.parameters(), cfg.lr
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=total,
                                                pct_start=float(min(0.5, max(cfg.warmup, 2.0 / total))),
                                                anneal_strategy="cos")
    amp = bool(cfg.amp and device.type == "cuda")
    try:                                   # torch >= 2.3
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):    # older torch on some clusters
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best = {"score": -np.inf, "epoch": -1, "state": None}
    hist, t0, sched_left = [], time.time(), total
    for epoch in range(cfg.epochs):
        model.train()
        tot, nb = 0.0, 0
        for bi, bidx in enumerate(C.iter_index_batches(tr_idx, cfg.batch, True, rng)):
            if limit_batches and bi >= limit_batches:
                break
            b = C.batch_from(store, bidx, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = training_loss(name, model, b, wt, wa, epoch, pool, gen, ctx, rng, cfg, amp=amp)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name} fold{fd.fold} seed{seed}: non-finite loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt)
            scaler.update()
            if sched_left > 0:
                sched.step()
                sched_left -= 1
            tot += float(loss.detach())
            nb += 1
        vX = {m: store.X[m][idx["val"]] for m in C.MODALITIES}
        vM = {m: store.M[m][idx["val"]] for m in C.MODALITIES}
        A, T, _ = predict(model, vX, vM, store.y_action[idx["val"]], store.y_task[idx["val"]], device, cfg, want_diag=False)
        vm = C.evaluate_targets(A, T, store.y_action[idx["val"]], store.y_task[idx["val"]])
        score = C.selection_score(vm)
        hist.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_score": score,
                     "val_task6_bal": vm["task6_balanced_accuracy"], "val_action_bal": vm["action_balanced_accuracy"]})
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if epoch - best["epoch"] >= cfg.patience:
            break
    train_seconds = time.time() - t0
    model.load_state_dict(best["state"])
    n_trans = int(np.isin(tr_idx, fd.idx["train"][fd.n_train_pure:]).sum()) if fd.n_train_transitions else 0
    return model, {"best": best, "hist": hist, "train_seconds": train_seconds, "pool": pool, "n_train": n_tr,
                   "n_train_transitions": n_trans}


def run_fit(name: str, seed: int, fd: FoldData, device, cfg=CFG, limit_batches: Optional[int] = None,
            out_root: Path = C.OUT_ROOT) -> Dict[str, Any]:
    model, info = fit_model(name, seed, fd, device, cfg, limit_batches)
    best, hist, train_seconds, pool = info["best"], info["hist"], info["train_seconds"], info["pool"]
    idx = fd.idx

    out_dir = C.fit_dir(name, fd.fold, seed, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
    torch.save(best["state"], out_dir / "model.pt")

    writer = C.FitWriter(out_dir, name, fd.fold, seed)
    writer.register_set("main", fd.test_meta.window_id.to_numpy(), fd.test_meta.y_action.to_numpy(),
                        fd.test_meta.y_task.to_numpy())
    if fd.extra is not None:
        writer.register_set("extra", fd.extra.meta.window_id.to_numpy(), fd.extra.y_action, fd.extra.y_task)
    ctx_eval = D.make_context(fd.stats, "cpu", realmask=fd.bank_eval)
    main_sc, extra_sc = eval_scenarios(fd)
    t1 = time.time()
    ms_per_window = np.nan
    sets = [("main", main_sc, fd.test_meta.y_action.to_numpy(), fd.test_meta.y_task.to_numpy())]
    if fd.extra is not None:
        sets.append(("extra", extra_sc, fd.extra.y_action, fd.extra.y_task))
    for set_name, scs, ya, yt in sets:
        for sc in scs:
            Xd, Md, _, _ = fd.degraded(set_name, sc, ctx_eval)
            ti = time.time()
            A, T, DG = predict(model, Xd, Md, ya, yt, device, cfg, want_diag=has_diag(name))
            if set_name == "main" and sc == "S0":
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms_per_window = 1000.0 * (time.time() - ti) / max(1, len(yt))
            if (set_name, sc) not in KEEP_LOGIT_DIAG:
                DG = {k: v for k, v in DG.items() if k not in ("uni_task", "joint_task")}
            writer.add(set_name, sc, A, T, ya, yt, diag=DG)
    reg = REGISTRY[name]
    rec = {"model": name, "fold_id": fd.fold, "seed": seed, "group": reg["group"], "kind": reg["kind"],
           "pool": reg["pool"] or "clean", "pool_size": len(pool), "test_subject_id": fd.subjects["test"][0],
           "n_params": Mo.n_params(model), "best_epoch": best["epoch"], "best_val_score": best["score"],
           "n_train": info["n_train"], "n_train_transitions": info["n_train_transitions"],
           "train_protocol": "pure+transitions" if info["n_train_transitions"] else "pure",
           "n_val": len(idx["val"]), "n_test": len(fd.test_meta),
           "n_extra": 0 if fd.extra is None else len(fd.extra), "train_seconds": round(train_seconds, 1),
           "eval_seconds": round(time.time() - t1, 1), "ms_per_window_gpu" if device.type == "cuda" else "ms_per_window_cpu":
           ms_per_window, "device": str(device), "limit_batches": limit_batches or 0,
           "cfg": json.dumps(asdict(cfg), sort_keys=True)}
    rec = writer.finalize(rec)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def resolve_models(args) -> List[str]:
    if args.models:
        names = [s.strip() for s in args.models.split(",") if s.strip()]
        bad = [n for n in names if n not in REGISTRY]
        if bad:
            raise SystemExit(f"unknown models {bad}; see --list")
        return names
    groups = GROUPS if args.group in (None, "all") else tuple(args.group.replace("+", ",").split(","))
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        raise SystemExit(f"unknown group(s) {bad}; choose from {GROUPS} (separate with '+' or ',')")
    return [n for n, r in REGISTRY.items() if r["group"] in groups]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default=None, help="fold id, or 'all'")
    ap.add_argument("--array-index", type=int, default=None, help="SLURM_ARRAY_TASK_ID -> sorted folds[i]")
    ap.add_argument("--group", default="all", help="proposed,ablation,baseline,reference or all")
    ap.add_argument("--models", default=None)
    ap.add_argument("--seeds", default=None, help="override, e.g. 42,43")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny data, 1 epoch, 3 batches")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit-train-batches", type=int, default=None)
    ap.add_argument("--limit-windows", type=int, default=None)
    ap.add_argument("--allow-missing-extra", action="store_true")
    ap.add_argument("--no-eval-cache", action="store_true", help="recompute degraded test sets per fit (saves ~9 GB RAM)")
    ap.add_argument("--no-transition-training", action="store_true",
                    help="train on pure windows only (protocol of the earlier paper); default trains every model "
                         "also on the training subjects' transition windows with mixture targets")
    ap.add_argument("--out", default=None, help="override V4_OUT_ROOT")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for n, r in REGISTRY.items():
            print(f"{n:16s} group={r['group']:10s} kind={r['kind']:5s} pool={str(r['pool']):5s} seeds={r['seeds']}")
        return
    out_root = Path(args.out) if args.out else C.OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    sm = C.load_split_map()
    folds = C.all_folds(sm)
    if args.array_index is not None:
        fold_list = [folds[args.array_index]]
    elif args.fold in (None, "all"):
        fold_list = folds
    else:
        fold_list = [int(args.fold)]
    names = resolve_models(args)
    device = torch.device(args.device) if args.device else C.device_auto()
    cfg = CFG
    limit_batches = args.limit_train_batches
    if args.smoke:
        cfg = replace(cfg, epochs=1, patience=1)
        limit_batches = limit_batches or 3
    if args.epochs:
        cfg = replace(cfg, epochs=args.epochs)
    print(f"device={device} | out={out_root} | models={names} | folds={fold_list}", flush=True)
    print(f"PHASE5_ROOT={C.PHASE5_ROOT}\nEXTRA_ROOT={C.EXTRA_ROOT}", flush=True)

    for fold in fold_list:
        todo = [(n, s) for n in names
                for s in ([int(x) for x in args.seeds.split(",")] if args.seeds else REGISTRY[n]["seeds"])
                if not C.fit_done(n, fold, s, out_root)]
        if not todo:
            print(f"[fold {fold}] all requested fits done", flush=True)
            continue
        fd = load_fold(fold, smoke=args.smoke, limit_windows=args.limit_windows,
                       allow_missing_extra=args.allow_missing_extra, eval_cache=not args.no_eval_cache,
                       train_transitions=not args.no_transition_training)
        ensure_fold_quality(fd, D.make_context(fd.stats, "cpu", realmask=fd.bank_eval), out_root)
        for i, (n, s) in enumerate(todo, 1):
            t0 = time.time()
            rec = run_fit(n, s, fd, device, cfg, limit_batches, out_root)
            print(f"[fold {fold}] [{i}/{len(todo)}] {n:16s} seed {s}: task6 BAcc={rec['task6_balanced_accuracy']:.4f} "
                  f"| best_epoch={rec['best_epoch']} | {time.time() - t0:.0f}s", flush=True)
        del fd
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
