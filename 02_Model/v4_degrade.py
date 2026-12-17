"""
STEP 2 — degradation library for V4 (single source of truth for every model).

Each scenario has
    family     what kind of failure (noise, weak signal, stuck channel, ...)
    mods       which sensor(s) it damages (indices into MODALITIES)
    severity   ordinal 0..1 used for Spearman(reliability, severity)
    target     integrity target r* per damaged sensor = share of the sensor's
               signal that is still trustworthy (clean sensor = 1). It depends
               only on what we did to the window, never on the class or intent.
    split      "std" (old 14 corruptions) | "real" (new realistic families used in
               training) | "heldout" (test only) | "removal" | "analysis" | "clean"

All operations act on fold-normalized tensors X (B,T,C) with masks M (B,T,C).
Training draws one scenario per batch (GPU generator). Evaluation builds one
deterministic realization per (scenario, fold) on CPU and reuses it for every
model, so all comparisons are paired.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from v4_common import CORRUPTION_SEED, ET_GAZE_X, ET_GAZE_Y, ET_GROUPS, ET_REAL, FS, MODALITIES, STRIDE, stable_seed

EEG, EMG, ET = 0, 1, 2


def _snr_target(db: float) -> float:
    s = 10.0 ** (db / 10.0)
    return s / (1.0 + s)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
SPECS: Dict[str, Dict[str, Any]] = {}


def _reg(name, family, mods, severity, target, split, **params):
    SPECS[name] = dict(family=family, mods=tuple(mods), severity=float(severity), target=target,
                       split=split, params=params)


_reg("S0", "clean", (), 0.0, {}, "clean")
_reg("S1", "removal", (EEG,), 1.0, {}, "removal", drop=("EEG",))
_reg("S2", "removal", (EMG,), 1.0, {}, "removal", drop=("EMG",))
_reg("S3", "removal", (ET,), 1.0, {}, "removal", drop=("ET",))
_reg("S4", "removal", (EMG, ET), 1.0, {}, "removal", drop=("EMG", "ET"))
_reg("S5", "removal", (EEG, ET), 1.0, {}, "removal", drop=("EEG", "ET"))
_reg("S6", "removal", (EEG, EMG), 1.0, {}, "removal", drop=("EEG", "EMG"))
for mi, mn in ((EEG, "EEG"), (EMG, "EMG")):
    for lv, db in enumerate((20.0, 10.0, 0.0), 1):
        _reg(f"{mn}_SNR{int(db)}", "noise", (mi,), lv / 3, {mi: _snr_target(db)}, "std", snr_db={mn: db})
for lv, f in enumerate((0.25, 0.50, 0.75), 1):
    _reg(f"ET_INVALID{int(f * 100)}", "invalid", (ET,), f, {ET: 1 - f}, "std", invalid={"ET": f})
_reg("ET_BLOCK50", "block", (ET,), 0.5, {ET: 0.5}, "std", block={"ET": 0.5})
_reg("MIXED_MODERATE", "mixed", (EEG, EMG, ET), 0.5, {EEG: _snr_target(10), EMG: _snr_target(10), ET: 0.5},
     "std", snr_db={"EEG": 10.0, "EMG": 10.0}, invalid={"ET": 0.5})
# --- realistic families used in training (observed in our own lab) ---------
for mi, mn in ((EEG, "EEG"), (EMG, "EMG")):
    for lv, a in enumerate((0.50, 0.25, 0.10), 1):
        _reg(f"{mn}_ATTEN{int(a * 100)}", "weak_signal", (mi,), lv / 3, {mi: a}, "real", atten={mn: a})
for mi, mn in ((EEG, "EEG"), (EMG, "EMG"), (ET, "ET")):
    for lv, f in enumerate((0.25, 0.50, 0.75), 1):
        _reg(f"{mn}_CHLOSS{int(f * 100)}", "channel_loss", (mi,), f, {mi: None}, "real", chloss={mn: f})
    for lv, f in enumerate((0.50, 1.00), 1):
        _reg(f"{mn}_FLAT{int(f * 100)}", "stuck", (mi,), f, {mi: None}, "real", flat={mn: f})
_reg("EMG_OFFSKIN", "off_skin", (EMG,), 1.0, {EMG: 0.0}, "real", offskin=True)
_reg("ET_REALMASK", "real_dropout", (ET,), 0.6, {ET: None}, "real", realmask=True)
# --- held-out families (never used in training) -----------------------------
for mi, mn in ((EEG, "EEG"), (EMG, "EMG")):
    for lv, (n, amp) in enumerate(((3, 6.0), (6, 10.0)), 1):
        _reg(f"{mn}_SPIKE{lv}", "spikes", (mi,), lv / 2, {}, "heldout", spikes={mn: (n, amp)})
    for lv, amp in enumerate((1.5, 3.0), 1):
        _reg(f"{mn}_DRIFT{lv}", "drift", (mi,), lv / 2, {}, "heldout", drift={mn: amp})
_reg("EEG_CAPOFF", "cap_off", (EEG,), 1.0, {}, "heldout", capoff=True)
for k in (1, 2, 3):
    _reg(f"ET_GAZEOFF{k}", "gaze_offset", (ET,), k / 3, {}, "heldout", gazeoff=float(k))
for ms, k in ((500, 2), (1000, 4)):
    _reg(f"ET_DESYNC{ms}", "desync", (ET,), k / 4, {}, "heldout", desync_strides=k)
_reg("ET_REDUCED6", "reduced_et", (ET,), 0.8, {}, "heldout", reduced6=True)   # live-export ET: 6 inputs, stuck pupil
# --- analysis only: keep one ET channel group ------------------------------
for g in ET_GROUPS:
    _reg(f"ET_KEEP_{g}", "et_group", (ET,), 0.0, {}, "analysis", keep_et=g)

TRAIN_POOL_STD: Tuple[str, ...] = (
    "EEG_SNR20", "EEG_SNR10", "EEG_SNR0", "EMG_SNR20", "EMG_SNR10", "EMG_SNR0",
    "ET_INVALID25", "ET_INVALID50", "ET_INVALID75", "ET_BLOCK50", "MIXED_MODERATE", "S1", "S2", "S3")
TRAIN_POOL_FULL: Tuple[str, ...] = TRAIN_POOL_STD + tuple(n for n, s in SPECS.items() if s["split"] == "real")
STANDARD_EVAL: Tuple[str, ...] = (
    "S0", "S1", "S2", "S3", "S4", "S5", "S6", "EEG_SNR20", "EEG_SNR10", "EEG_SNR0", "EMG_SNR20", "EMG_SNR10",
    "EMG_SNR0", "ET_INVALID25", "ET_INVALID50", "ET_INVALID75", "ET_BLOCK50", "MIXED_MODERATE")
EVAL_MAIN: Tuple[str, ...] = STANDARD_EVAL + tuple(
    n for n, s in SPECS.items() if s["split"] in ("real", "heldout", "analysis"))
EVAL_EXTRA: Tuple[str, ...] = ("S0", "ET_INVALID50", "EMG_ATTEN25", "MIXED_MODERATE")
#: robustness summaries, fixed before results
ROBUST_STD: Tuple[str, ...] = STANDARD_EVAL[1:]                       # the 17 of the earlier paper
ROBUST_REAL: Tuple[str, ...] = tuple(n for n, s in SPECS.items() if s["split"] == "real")
ROBUST_HELDOUT: Tuple[str, ...] = tuple(n for n, s in SPECS.items() if s["split"] == "heldout")

assert len(set(EVAL_MAIN)) == len(EVAL_MAIN)


def affected(name: str) -> Tuple[int, ...]:
    return SPECS[name]["mods"]


# ---------------------------------------------------------------------------
# Context (per fold): raw-zero in z units for physical attenuation, real ET masks
# ---------------------------------------------------------------------------
def make_context(stats: Dict[str, Dict[str, np.ndarray]], device, realmask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {"z0": {}}
    for m in MODALITIES:
        z0 = -stats[m]["mean"] / stats[m]["std"]
        ctx["z0"][m] = torch.tensor(np.nan_to_num(z0), dtype=torch.float32, device=device)
    ctx["realmask"] = None if realmask is None or len(realmask) == 0 else torch.as_tensor(
        realmask, dtype=torch.uint8, device=device)
    return ctx


# ---------------------------------------------------------------------------
# Primitive operations (all return new tensors)
# ---------------------------------------------------------------------------
def _noise(x, m, db, gen):
    valid = (m > 0).to(x.dtype)
    denom = valid.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    power = ((x * valid) ** 2).sum(dim=(1, 2), keepdim=True) / denom
    sigma = (power / (10.0 ** (db / 10.0))).clamp_min(1e-12).sqrt()
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * sigma
    return (x + noise * valid) * valid


def _invalid(x, m, f, gen):
    B, T, _ = x.shape
    keep = (torch.rand((B, T, 1), generator=gen, device=x.device) >= f).to(x.dtype)
    return x * keep, m * keep


def _block(x, m, f, gen):
    B, T, _ = x.shape
    L = max(1, min(T, int(round(T * f))))
    s = torch.randint(0, max(1, T - L + 1), (B,), generator=gen, device=x.device)
    t = torch.arange(T, device=x.device)[None, :]
    keep = (~((t >= s[:, None]) & (t < s[:, None] + L))).to(x.dtype).unsqueeze(-1)
    return x * keep, m * keep


def _choose(B, C, allowed: List[int], k: int, gen, device):
    sel = torch.zeros((B, C), dtype=torch.bool, device=device)
    if k <= 0:
        return sel
    scores = torch.rand((B, len(allowed)), generator=gen, device=device)
    top = scores.topk(k, dim=1).indices
    al = torch.as_tensor(allowed, device=device)
    sel.scatter_(1, al[top], True)
    return sel


def _allowed(mod: str, C: int) -> List[int]:
    return ET_REAL if mod == "ET" else list(range(C))


def _first_valid_value(x, m):
    valid = m > 0
    first = valid.to(torch.float32).argmax(dim=1)                       # (B,C) first valid t
    val = x.gather(1, first.unsqueeze(1)).squeeze(1)
    return torch.where(valid.any(dim=1), val, torch.zeros_like(val))


def _lowpass(z, k: int = 25):
    """Box low-pass along time for (B,T,C)."""
    zt = z.transpose(1, 2)
    w = torch.ones((zt.shape[1], 1, k), device=z.device, dtype=z.dtype) / k
    return torch.nn.functional.conv1d(zt, w, padding=k // 2, groups=zt.shape[1])[:, :, :z.shape[1]].transpose(1, 2)


# ---------------------------------------------------------------------------
# Main entry: one batch, one scenario
# ---------------------------------------------------------------------------
def apply(batch: Dict[str, torch.Tensor], name: str, gen: torch.Generator, ctx: Dict[str, Any]
          ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Return (degraded batch, integrity target (B,3)). Labels are never touched."""
    spec = SPECS[name]
    p = spec["params"]
    out = dict(batch)
    B = out["X_EEG"].shape[0]
    dev = out["X_EEG"].device
    target = torch.ones((B, 3), device=dev)

    def get(mod):
        return out[f"X_{mod}"], out[f"M_{mod}"]

    def put(mod, x, m):
        out[f"X_{mod}"], out[f"M_{mod}"] = x, m

    for mod in p.get("drop", ()):
        x, m = get(mod)
        put(mod, torch.zeros_like(x), torch.zeros_like(m))
    for mod, db in p.get("snr_db", {}).items():
        x, m = get(mod)
        put(mod, _noise(x, m, db, gen), m)
    for mod, f in p.get("invalid", {}).items():
        x, m = get(mod)
        put(mod, *_invalid(x, m, f, gen))
    for mod, f in p.get("block", {}).items():
        x, m = get(mod)
        put(mod, *_block(x, m, f, gen))
    for mod, a in p.get("atten", {}).items():                           # physical: raw * a
        x, m = get(mod)
        z0 = ctx["z0"][mod].to(x.dtype)[None, None, :]
        put(mod, (a * x + (1.0 - a) * z0) * m, m)
    for mod, f in p.get("chloss", {}).items():
        x, m = get(mod)
        al = _allowed(mod, x.shape[2])
        k = int(round(f * len(al)))
        sel = _choose(B, x.shape[2], al, k, gen, dev)[:, None, :]
        put(mod, x.masked_fill(sel, 0.0), m.masked_fill(sel, 0.0))
        target[:, MODALITIES.index(mod)] = 1.0 - k / len(al)
    for mod, f in p.get("flat", {}).items():                             # stuck: mask stays valid
        x, m = get(mod)
        al = _allowed(mod, x.shape[2])
        k = int(round(f * len(al)))
        sel = _choose(B, x.shape[2], al, k, gen, dev)
        val = _first_valid_value(x, m)
        stuck = val[:, None, :].expand_as(x) * m
        put(mod, torch.where(sel[:, None, :], stuck, x), m)
        target[:, MODALITIES.index(mod)] = 1.0 - k / len(al)
    if p.get("offskin"):                                                 # saturated, common-mode envelope
        x, m = get("EMG")
        common = _lowpass(torch.randn((B, x.shape[1], 1), generator=gen, device=dev)) * 3.0
        own = torch.randn(x.shape, generator=gen, device=dev) * 0.2
        put("EMG", (8.0 + common + own) * m, m)
    if p.get("realmask"):
        x, m = get("ET")
        bank = ctx.get("realmask")
        if bank is None:
            raise RuntimeError("ET_REALMASK needs the real-mask bank (run v4_extra_windows.py)")
        idx = torch.randint(0, bank.shape[0], (B,), generator=gen, device=bank.device).to(bank.device)
        tm = bank[idx].to(dev).to(x.dtype).unsqueeze(-1)
        put("ET", x * tm, m * tm)
        target[:, ET] = tm.squeeze(-1).mean(dim=1)
    for mod, (n, amp) in p.get("spikes", {}).items():
        x, m = get(mod)
        T, Cc = x.shape[1], x.shape[2]
        L = 25
        hann = torch.hann_window(L + 2, periodic=False, device=dev, dtype=x.dtype)[1:-1]
        add = torch.zeros_like(x)
        bi = torch.arange(B, device=dev)[:, None].expand(B, L)
        for _ in range(n):
            s = torch.randint(0, T - L, (B,), generator=gen, device=dev)
            c = torch.randint(0, Cc, (B,), generator=gen, device=dev)
            sign = torch.randint(0, 2, (B,), generator=gen, device=dev).to(x.dtype) * 2 - 1
            ti = s[:, None] + torch.arange(L, device=dev)[None, :]
            add.index_put_((bi, ti, c[:, None].expand(B, L)), hann[None, :] * (amp * sign)[:, None], accumulate=True)
        put(mod, (x + add) * m, m)
    for mod, amp in p.get("drift", {}).items():
        x, m = get(mod)
        T, Cc = x.shape[1], x.shape[2]
        f = 0.2 + 0.3 * torch.rand((B, 1, Cc), generator=gen, device=dev)
        ph = 2 * math.pi * torch.rand((B, 1, Cc), generator=gen, device=dev)
        t = (torch.arange(T, device=dev, dtype=x.dtype) / FS)[None, :, None]
        put(mod, (x + amp * torch.sin(2 * math.pi * f * t + ph)) * m, m)
    if p.get("capoff"):                                                  # every EEG channel = same signal
        x, m = get("EEG")
        w = (m > 0).to(x.dtype)
        common = (x * w).sum(dim=2, keepdim=True) / w.sum(dim=2, keepdim=True).clamp_min(1.0)
        common = common + _lowpass(torch.randn((B, x.shape[1], 1), generator=gen, device=dev)) * 2.0
        own = torch.randn(x.shape, generator=gen, device=dev) * 0.05
        put("EEG", (common + own) * m, m)
    if "gazeoff" in p:
        x, m = get("ET")
        k = p["gazeoff"]
        th = 2 * math.pi * torch.rand((B,), generator=gen, device=dev)
        x = x.clone()
        for cx in ET_GAZE_X:
            x[:, :, cx] = (x[:, :, cx] + k * torch.cos(th)[:, None]) * m[:, :, cx]
        for cy in ET_GAZE_Y:
            x[:, :, cy] = (x[:, :, cy] + k * torch.sin(th)[:, None]) * m[:, :, cy]
        put("ET", x, m)
    if p.get("reduced6"):                                                # 6 inputs, pupils stuck
        x, m = get("ET")
        keep = torch.zeros(x.shape[2], dtype=torch.bool, device=dev)
        keep[ET_GROUPS["PUPIL"] + ET_GROUPS["GAZE2D"]] = True
        val = _first_valid_value(x, m)
        x2 = x.clone()
        for c in ET_GROUPS["PUPIL"]:
            x2[:, :, c] = val[:, c][:, None] * m[:, :, c]
        put("ET", x2 * keep, m * keep)
    if "keep_et" in p:
        x, m = get("ET")
        keep = torch.zeros(x.shape[2], dtype=torch.bool, device=dev)
        keep[ET_GROUPS[p["keep_et"]]] = True
        put("ET", x * keep, m * keep)
    if "desync_strides" in p and "partner_X_ET" in batch:               # partners supplied by the caller
        k = (batch["partner_ok"] > 0)[:, None, None]
        xs, ms = out["X_ET"], out["M_ET"]
        shift = int(p["desync_strides"]) * STRIDE
        rolled_x, rolled_m = torch.roll(xs, shifts=shift, dims=1), torch.roll(ms, shifts=shift, dims=1)
        put("ET", torch.where(k, batch["partner_X_ET"], rolled_x), torch.where(k, batch["partner_M_ET"], rolled_m))

    for mi, tval in spec["target"].items():
        if tval is not None:
            target[:, mi] = float(tval)
    for k in ("partner_X_ET", "partner_M_ET", "partner_ok"):
        out.pop(k, None)
    return out, target


# ---------------------------------------------------------------------------
# Evaluation helpers: one deterministic realization per (scenario, fold)
# ---------------------------------------------------------------------------
def eval_generator(name: str, fold_id: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(stable_seed(name, CORRUPTION_SEED, int(fold_id)))
    return g


def desync_partners(meta, strides: int) -> Tuple[np.ndarray, np.ndarray]:
    """Index of the window `strides` earlier in the same trial (or -1)."""
    key = list(zip(meta["trial_key"].astype(str), meta["start_idx"].astype("int64")))
    pos = {k: i for i, k in enumerate(key)}
    partner = np.array([pos.get((t, s - strides * STRIDE), -1) for t, s in key], dtype=np.int64)
    return partner, (partner >= 0).astype(np.uint8)


def degrade_set(X: Dict[str, np.ndarray], M: Dict[str, np.ndarray], name: str, fold_id: int,
                ctx_cpu: Dict[str, Any], meta=None, chunk: int = 512):
    """Degrade a whole evaluation set on CPU. Returns (X', M', target (N,3), flags (N,))."""
    if name == "S0":
        n = len(next(iter(X.values())))
        return X, M, np.ones((n, 3), np.float32), np.zeros(n, np.uint8)
    gen = eval_generator(name, fold_id)
    p = SPECS[name]["params"]
    n = len(X["EEG"])
    partner = ok = None
    if "desync_strides" in p:
        if meta is None or "start_idx" not in meta:
            raise RuntimeError("desync needs trial_key/start_idx metadata")
        partner, ok = desync_partners(meta, int(p["desync_strides"]))
    Xo = {m: np.empty_like(X[m]) for m in MODALITIES}
    Mo = {m: np.empty_like(M[m]) for m in MODALITIES}
    tgt = np.ones((n, 3), np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        b = {f"X_{m}": torch.from_numpy(np.ascontiguousarray(X[m][sl])).float() for m in MODALITIES}
        b.update({f"M_{m}": torch.from_numpy(np.ascontiguousarray(M[m][sl])).float() for m in MODALITIES})
        if partner is not None:
            pi = partner[sl]
            src = np.where(pi >= 0, pi, np.arange(sl.start, sl.stop))
            b["partner_X_ET"] = torch.from_numpy(X["ET"][src]).float()
            b["partner_M_ET"] = torch.from_numpy(M["ET"][src]).float()
            b["partner_ok"] = torch.from_numpy(ok[sl])
        o, t = apply(b, name, gen, ctx_cpu)
        for m in MODALITIES:
            Xo[m][sl] = o[f"X_{m}"].numpy().astype(X[m].dtype)
            Mo[m][sl] = (o[f"M_{m}"].numpy() > 0.5).astype(M[m].dtype)
        tgt[sl] = t.numpy()
    flags = np.ones(n, np.uint8) if partner is None else ok
    return Xo, Mo, tgt, flags


__all__ = [n for n in dir() if not n.startswith("_")]
