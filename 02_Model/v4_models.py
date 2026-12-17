"""
STEP 3 — every model of the V4 study.

  * shared GroupNorm temporal encoder (the Phase-6B encoder) for EVERY model, so
    differences come from fusion, not from the encoder
  * baselines copied from Phase-6A (concat / mean / gated / late / early)
  * TMC: trusted multi-view classification (Han et al., TPAMI 2022) — per-sensor
    Dirichlet evidence combined with the reduced Dempster rule
  * BioGazeFormerV4 (proposed): reliability-discounted evidential fusion

V4 in one paragraph
    Each sensor m has an encoder -> embedding z_m, five observable quality
    features q_m and its own evidence head (Dirichlet evidence e_m over intents).
    A reliability network predicts r_m in [0,1] from (z_m, q_m, context from the
    other sensors). It is trained ONLY against the integrity target r*
    (share of the signal still trustworthy; clean = 1), so it cannot learn intent.
    A joint source (modality-token transformer) sees every token plus a learned
    "degradation embedding" scaled by (1 - r_m). Fused evidence
        E = e_joint + sum_m r_m * e_m          (evidence discounting + cumulative fusion)
    gives alpha = E + 1, the intent belief alpha / sum(alpha), and readouts:
        vacuity u = K / S, u_full (all present sensors fully trusted),
        u_sensor = u - u_full (uncertainty caused by unreliable sensors),
        dissonance (evidence split between intents), conflict between sensors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from v4_common import MODALITIES

# ============================================================================
# Shared building blocks
# ============================================================================


@dataclass(frozen=True)
class EncoderConfig:
    d_model: int = 96
    n_blocks: int = 3
    kernel_size: int = 7
    dropout: float = 0.15
    pool: str = "masked_mean_max"


ENC = EncoderConfig()


def masked_pool(seq: torch.Tensor, mask_t: torch.Tensor, mode: str) -> torch.Tensor:
    """seq (B,T,D), mask_t (B,T,1). A fully absent stream pools to exactly zero."""
    if mask_t.ndim == 2:
        mask_t = mask_t.unsqueeze(-1)
    m = mask_t.to(seq.dtype)
    mean = (seq * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    if mode == "masked_mean":
        return mean
    mx = seq.masked_fill(m <= 0, torch.finfo(seq.dtype).min).max(dim=1).values
    valid = (m > 0).any(dim=1).expand_as(mx)
    mx = torch.where(valid, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


class ConvBlock(nn.Module):
    """Phase-6B residual block (GroupNorm)."""

    def __init__(self, d: int, k: int, p: float, dilation: int):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.net = nn.Sequential(nn.Conv1d(d, d, k, padding=pad, dilation=dilation), nn.GroupNorm(1, d), nn.GELU(),
                                 nn.Dropout(p), nn.Conv1d(d, d, 1), nn.Dropout(p))

    def forward(self, x):
        return x + self.net(x)


class ModalityEncoder(nn.Module):
    def __init__(self, in_ch: int, cfg: EncoderConfig = ENC):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Conv1d(in_ch, cfg.d_model, 1)
        self.blocks = nn.ModuleList([ConvBlock(cfg.d_model, cfg.kernel_size, cfg.dropout, 2 ** i)
                                     for i in range(cfg.n_blocks)])
        self.out_dim = cfg.d_model * (2 if cfg.pool == "masked_mean_max" else 1)

    def forward(self, x, m):
        time_mask = (m.sum(dim=-1, keepdim=True) > 0).to(x.dtype)
        h = self.proj(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        seq = h.transpose(1, 2)
        pooled = masked_pool(seq, time_mask, self.cfg.pool)
        present = (time_mask.sum(dim=1) > 0).to(x.dtype)
        return seq, pooled, present, time_mask


class Heads(nn.Module):
    def __init__(self, d_in: int, p: float):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d_in, d_in), nn.GELU(), nn.Dropout(p))
        self.action = nn.Linear(d_in, 2)
        self.task = nn.Linear(d_in, 6)

    def forward(self, z):
        h = self.trunk(z)
        return {"action": self.action(h), "task": self.task(h)}


def signal_quality_features(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Five label-free quality features per sensor (identical to Phase-6B)."""
    mf = m.to(x.dtype)
    coverage = mf.mean(dim=(1, 2))
    time_cov = (m.sum(dim=-1) > 0).to(x.dtype).mean(dim=1)
    chan_cov = (m.sum(dim=1) > 0).to(x.dtype).mean(dim=1)
    denom = mf.sum(dim=(1, 2)).clamp_min(1.0)
    rms = torch.sqrt(((x * mf) ** 2).sum(dim=(1, 2)) / denom + 1e-8)
    dx = x[:, 1:] - x[:, :-1]
    dm = mf[:, 1:] * mf[:, :-1]
    drms = torch.sqrt(((dx * dm) ** 2).sum(dim=(1, 2)) / dm.sum(dim=(1, 2)).clamp_min(1.0) + 1e-8)
    return torch.stack([coverage, time_cov, chan_cov, torch.log1p(rms), torch.log1p(drms)], dim=-1)


def all_quality(b: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([signal_quality_features(b[f"X_{m}"], b[f"M_{m}"]) for m in MODALITIES], dim=1)


# ============================================================================
# Evidential utilities
# ============================================================================
EVID_CLAMP = 10.0


def evidence_exp(o: torch.Tensor) -> torch.Tensor:
    return torch.exp(o.float().clamp(-EVID_CLAMP, EVID_CLAMP))


def vacuity(alpha: torch.Tensor) -> torch.Tensor:
    return alpha.shape[-1] / alpha.sum(-1)


def dissonance(alpha: torch.Tensor) -> torch.Tensor:
    """Jøsang's dissonance of the belief masses b = (alpha - 1) / S."""
    S = alpha.sum(-1, keepdim=True)
    b = (alpha - 1.0) / S
    bj, bk = b.unsqueeze(-1), b.unsqueeze(-2)
    s = bj + bk
    bal = torch.where(s > 1e-12, 1.0 - (bj - bk).abs() / s.clamp_min(1e-12), torch.zeros_like(s))
    K = b.shape[-1]
    bal = bal * (1.0 - torch.eye(K, device=b.device, dtype=b.dtype))
    num = (bal * b.unsqueeze(-2)).sum(-1)
    den = b.sum(-1, keepdim=True) - b
    return (b * num / den.clamp_min(1e-12) * (den > 1e-12)).sum(-1)


def degree_of_conflict(alphas: List[torch.Tensor], present: torch.Tensor) -> torch.Tensor:
    """Mean pairwise Jøsang degree of conflict between the (discounted) sensor opinions."""
    tot = torch.zeros(alphas[0].shape[0], device=alphas[0].device)
    cnt = torch.zeros_like(tot)
    for i in range(len(alphas)):
        for j in range(i + 1, len(alphas)):
            pi = alphas[i] / alphas[i].sum(-1, keepdim=True)
            pj = alphas[j] / alphas[j].sum(-1, keepdim=True)
            pd = 0.5 * (pi - pj).abs().sum(-1)
            cc = (1 - vacuity(alphas[i])) * (1 - vacuity(alphas[j]))
            both = present[:, i] * present[:, j]
            tot = tot + pd * cc * both
            cnt = cnt + both
    return tot / cnt.clamp_min(1.0)


def edl_loss(alpha: torch.Tensor, y: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
    """Per-sample EDL 'digamma' loss (Sensoy et al. 2018), optionally class-weighted."""
    S = alpha.sum(-1)
    ll = torch.digamma(S) - torch.digamma(alpha.gather(1, y[:, None]).squeeze(1))
    return ll * (w[y] if w is not None else 1.0)


def kl_misleading(alpha: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """KL[Dir(alpha_tilde) || Dir(1)] with the target evidence removed (per sample)."""
    K = alpha.shape[-1]
    oh = F.one_hot(y, K).to(alpha.dtype)
    a = oh + (1 - oh) * alpha
    S = a.sum(-1)
    return (torch.lgamma(S) - math.lgamma(K) - torch.lgamma(a).sum(-1)
            + ((a - 1) * (torch.digamma(a) - torch.digamma(S)[:, None])).sum(-1))


# ============================================================================
# Baselines (Phase-6A fusion families, shared GroupNorm encoder)
# ============================================================================
class ConcatFusion(nn.Module):
    def __init__(self, dims: List[int], p: float):
        super().__init__()
        self.out_dim = sum(dims)

    def forward(self, pooled, present, seqs=None, seq_masks=None):
        return torch.cat([p * pr for p, pr in zip(pooled, present)], dim=-1)


class MeanFusion(nn.Module):
    def __init__(self, dims: List[int], p: float):
        super().__init__()
        self.out_dim = dims[0]

    def forward(self, pooled, present, seqs=None, seq_masks=None):
        stack = torch.stack(pooled, dim=1)
        avail = torch.cat(present, dim=-1)
        return (stack * avail.unsqueeze(-1)).sum(dim=1) / avail.sum(dim=1, keepdim=True).clamp_min(1.0)


class GatedFusion(nn.Module):
    def __init__(self, dims: List[int], p: float):
        super().__init__()
        d = dims[0]
        self.gate = nn.Sequential(nn.Linear(sum(dims), d), nn.GELU(), nn.Dropout(p), nn.Linear(d, len(dims)))
        self.out_dim = d

    def forward(self, pooled, present, seqs=None, seq_masks=None):
        avail = torch.cat(present, dim=-1) > 0
        logits = self.gate(torch.cat([p * pr for p, pr in zip(pooled, present)], dim=-1)).masked_fill(~avail, -1e4)
        none = ~avail.any(dim=1)
        if none.any():
            logits = logits.clone()
            logits[none] = 0.0
        w = torch.softmax(logits, dim=-1) * avail.to(logits.dtype)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return (torch.stack(pooled, dim=1) * w.unsqueeze(-1)).sum(dim=1)


FUSIONS = {"concat": ConcatFusion, "mean": MeanFusion, "gated": GatedFusion}


class BaselineModel(nn.Module):
    def __init__(self, modalities: Sequence[str], fusion: str, dims: Dict[str, int], late: bool = False,
                 enc: EncoderConfig = ENC):
        super().__init__()
        self.modalities = list(modalities)
        self.late = late
        self.encoders = nn.ModuleDict({m: ModalityEncoder(dims[m], enc) for m in self.modalities})
        d_pool = enc.d_model * 2
        if late:
            self.heads = nn.ModuleDict({m: Heads(d_pool, enc.dropout) for m in self.modalities})
            self.fusion = None
        else:
            cls = FUSIONS[fusion]
            self.fusion = (cls([d_pool] * len(self.modalities), enc.dropout, d_seq=enc.d_model)
                           if getattr(cls, "needs_seqs", False) else cls([d_pool] * len(self.modalities), enc.dropout))
            self.heads = Heads(self.fusion.out_dim, enc.dropout)

    def forward(self, b):
        pooled, present, seqs, tms = [], [], [], []
        for m in self.modalities:
            s, p, pr, tm = self.encoders[m](b[f"X_{m}"], b[f"M_{m}"])
            pooled.append(p)
            present.append(pr)
            seqs.append(s)
            tms.append(tm)
        if self.late:
            outs = [self.heads[m](p) for m, p in zip(self.modalities, pooled)]
            avail = torch.cat(present, dim=-1)
            w = avail / avail.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return {k: sum(o[k] * w[:, i:i + 1] for i, o in enumerate(outs)) for k in ("action", "task")}
        return self.heads(self.fusion(pooled, present, seqs=seqs, seq_masks=tms))


class EarlyFusionModel(nn.Module):
    def __init__(self, modalities: Sequence[str], dims: Dict[str, int], enc: EncoderConfig = ENC):
        super().__init__()
        self.modalities = list(modalities)
        self.encoder = ModalityEncoder(sum(dims[m] for m in self.modalities), enc)
        self.heads = Heads(self.encoder.out_dim, enc.dropout)

    def forward(self, b):
        x = torch.cat([b[f"X_{m}"] for m in self.modalities], dim=-1)
        m = torch.cat([b[f"M_{m}"] for m in self.modalities], dim=-1)
        return self.heads(self.encoder(x, m)[1])


# ============================================================================
# TMC — trusted multi-view classification (evidential baseline)
# ============================================================================
def ds_combine(a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
    """Reduced Dempster rule for two Dirichlet opinions (Han et al. 2022)."""
    K = a1.shape[-1]
    S1, S2 = a1.sum(-1, keepdim=True), a2.sum(-1, keepdim=True)
    b1, b2 = (a1 - 1) / S1, (a2 - 1) / S2
    u1, u2 = K / S1, K / S2
    bb = b1.unsqueeze(-1) * b2.unsqueeze(-2)
    C = bb.sum(dim=(-1, -2)) - torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
    scale = (1 - C).clamp_min(1e-6).unsqueeze(-1)
    b = (b1 * b2 + b1 * u2 + b2 * u1) / scale
    u = (u1 * u2) / scale
    S = K / u.clamp_min(1e-8)
    return b * S + 1.0


class TMC(nn.Module):
    def __init__(self, dims: Dict[str, int], enc: EncoderConfig = ENC):
        super().__init__()
        self.encoders = nn.ModuleDict({m: ModalityEncoder(dims[m], enc) for m in MODALITIES})
        self.heads = nn.ModuleDict({m: Heads(enc.d_model * 2, enc.dropout) for m in MODALITIES})

    def forward(self, b, diagnostics: bool = False):
        al_t, al_a, pres = [], [], []
        for m in MODALITIES:
            _, p, pr, _ = self.encoders[m](b[f"X_{m}"], b[f"M_{m}"])
            o = self.heads[m](p)
            with torch.autocast(device_type=p.device.type, enabled=False):
                al_t.append(F.softplus(o["task"].float()) * pr.float() + 1.0)   # absent -> vacuous
                al_a.append(F.softplus(o["action"].float()) * pr.float() + 1.0)
            pres.append(pr.float())
        with torch.autocast(device_type=al_t[0].device.type, enabled=False):
            ft, fa = al_t[0], al_a[0]
            for i in range(1, len(MODALITIES)):
                ft, fa = ds_combine(ft, al_t[i]), ds_combine(fa, al_a[i])
        out = {"task": torch.log(ft), "action": torch.log(fa), "alpha_task": ft, "alpha_action": fa,
               "view_alpha_task": al_t, "view_alpha_action": al_a, "present": torch.cat(pres, dim=-1)}
        if diagnostics:
            out["diag"] = {"u_view": torch.stack([vacuity(a) for a in al_t], dim=-1), "u": vacuity(ft),
                           "diss6": dissonance(ft)}
        return out


# ============================================================================
# BioGazeFormerV4 (proposed)
# ============================================================================
@dataclass(frozen=True)
class V4Spec:
    name: str = "V4"
    use_unimodal: bool = True          # discounted sensor evidence in the fusion (fallback by construction)
    discount: bool = True              # fusion uses r (False -> availability only)
    rel_loss: str = "integrity"        # "integrity" (BCE to r*) | "hinge" (ranking loss) | "none" (end-to-end)
    detach_rel: bool = True            # r is learned only from its own target (no gradient from fusion)
    rel_context: bool = True           # reliability sees the other sensors (cross-modal consistency)
    pool: str = "full"                 # training corruption pool: "full" | "std"


@dataclass(frozen=True)
class V4Config:
    fusion_dim: int = 192
    anchor_heads: int = 4
    anchor_layers: int = 2
    rel_hidden: int = 96
    quality_dim: int = 5


class ReliabilityNetV4(nn.Module):
    """r_m in [0,1] from the sensor's embedding, its standardized quality features and cross-sensor context.

    The quality features are standardized with statistics of CLEAN training windows (buffers set once per
    fit by set_quality_norm and saved in the state dict), so a damaged window shows up as large z-scores.
    """

    def __init__(self, d: int, qdim: int, hidden: int, p: float, context: bool):
        super().__init__()
        self.context = context
        self.norm = nn.LayerNorm(d)
        self.cnorm = nn.LayerNorm(d) if context else None
        self.register_buffer("q_mean", torch.zeros(qdim))
        self.register_buffer("q_std", torch.ones(qdim))
        self.qproj = nn.Sequential(nn.Linear(qdim, hidden), nn.GELU())
        d_in = d + hidden + (2 * d if context else 0)
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[-1].bias, math.log(0.9 / 0.1))

    def forward(self, z, q, ctx, present):
        zn = self.norm(z)
        qn = ((q - self.q_mean) / self.q_std).clamp(-20.0, 20.0)
        parts = [zn, self.qproj(qn)]
        if self.context:
            cn = self.cnorm(ctx)
            parts += [cn, zn * cn]
        return torch.sigmoid(self.net(torch.cat(parts, dim=-1))) * present


class JointAnchor(nn.Module):
    """Modality-token transformer; each token carries a learned degradation embedding scaled by (1 - rho)."""

    def __init__(self, d: int, n_heads: int, n_layers: int, p: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=2 * d, dropout=p,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.mod_emb = nn.Parameter(torch.randn(3, d) * 0.02)
        self.deg_emb = nn.Parameter(torch.randn(3, d) * 0.02)

    def forward(self, z_mod, present, rho):
        avail = torch.cat([present[m] for m in MODALITIES], dim=-1) > 0
        toks = torch.stack([z_mod[m] for m in MODALITIES], dim=1)
        toks = toks + self.mod_emb.unsqueeze(0) + (1.0 - rho).unsqueeze(-1).to(toks.dtype) * self.deg_emb.unsqueeze(0)
        pad = ~avail
        none = pad.all(dim=1)
        if none.any():
            pad = pad.clone()
            pad[none] = False
        h = self.enc(toks, src_key_padding_mask=pad)
        keep = (~pad).to(h.dtype).unsqueeze(-1)
        z = (h * keep).sum(dim=1) / keep.sum(dim=1).clamp_min(1.0)
        return torch.where(none.unsqueeze(-1), torch.zeros_like(z), z)


class BioGazeFormerV4(nn.Module):
    def __init__(self, dims: Dict[str, int], spec: V4Spec = V4Spec(), enc: EncoderConfig = ENC,
                 cfg: V4Config = V4Config()):
        super().__init__()
        self.spec, self.cfg = spec, cfg
        d = cfg.fusion_dim
        self.encoders = nn.ModuleDict({m: ModalityEncoder(dims[m], enc) for m in MODALITIES})
        self.rel = nn.ModuleDict({m: ReliabilityNetV4(d, cfg.quality_dim, cfg.rel_hidden, enc.dropout, spec.rel_context)
                                  for m in MODALITIES})
        self.joint = JointAnchor(d, cfg.anchor_heads, cfg.anchor_layers, enc.dropout)
        self.joint_heads = Heads(d, enc.dropout)
        self.uni_heads = nn.ModuleDict({m: Heads(d, enc.dropout) for m in MODALITIES}) if spec.use_unimodal else None

    @torch.no_grad()
    def set_quality_norm(self, q_mean: torch.Tensor, q_std: torch.Tensor) -> None:
        """q_mean, q_std: (3, 5) from clean training windows."""
        for j, m in enumerate(MODALITIES):
            self.rel[m].q_mean.copy_(q_mean[j])
            self.rel[m].q_std.copy_(q_std[j].clamp_min(1e-3))

    def reliability_parameters(self):
        return [p for p in self.rel.parameters()]

    def _context(self, z_mod, present):
        out = {}
        for m in MODALITIES:
            others = [n for n in MODALITIES if n != m]
            num = sum(z_mod[n] * present[n] for n in others)
            den = sum(present[n] for n in others).clamp_min(1.0)
            out[m] = num / den
        return out

    def _fuse(self, e_joint, e_uni, rho):
        E = e_joint
        if e_uni is not None:
            for j, m in enumerate(MODALITIES):
                E = E + rho[:, j:j + 1] * e_uni[m]
        return E + 1.0

    def forward(self, b, diagnostics: bool = False):
        z_mod, present, quality = {}, {}, {}
        for m in MODALITIES:
            _, pooled, present[m], _ = self.encoders[m](b[f"X_{m}"], b[f"M_{m}"])
            z_mod[m] = pooled * present[m]
            quality[m] = signal_quality_features(b[f"X_{m}"], b[f"M_{m}"])
        a = torch.cat([present[m] for m in MODALITIES], dim=-1)
        ctx = self._context(z_mod, present)
        r = torch.cat([self.rel[m](z_mod[m], quality[m], ctx[m], present[m]) for m in MODALITIES], dim=-1)
        rho = r.detach() if self.spec.detach_rel else r
        rho_f = rho if self.spec.discount else a
        zJ = self.joint(z_mod, present, rho_f)
        oJ = self.joint_heads(zJ)
        uni = {m: self.uni_heads[m](z_mod[m]) for m in MODALITIES} if self.uni_heads is not None else None
        with torch.autocast(device_type=zJ.device.type, enabled=False):
            rho32, a32 = rho_f.float(), a.float()
            eJ_t, eJ_a = evidence_exp(oJ["task"]), evidence_exp(oJ["action"])
            eu_t = {m: evidence_exp(uni[m]["task"]) * present[m].float() for m in MODALITIES} if uni else None
            eu_a = {m: evidence_exp(uni[m]["action"]) * present[m].float() for m in MODALITIES} if uni else None
            al_t = self._fuse(eJ_t, eu_t, rho32)
            al_a = self._fuse(eJ_a, eu_a, rho32)
            out = {"task": torch.log(al_t), "action": torch.log(al_a), "alpha_task": al_t, "alpha_action": al_a,
                   "joint_task": oJ["task"], "joint_action": oJ["action"], "reliability": r, "present": a32}
            if uni:
                out["uni"] = uni
            if diagnostics:
                if self.spec.discount:
                    zJf = self.joint(z_mod, present, a)
                    oJf = self.joint_heads(zJf)
                    al_full = self._fuse(evidence_exp(oJf["task"]), eu_t, a32)
                else:
                    al_full = al_t
                u = vacuity(al_t)
                u_full = vacuity(al_full)
                diag = {"r": r.float(), "u": u, "u_full": u_full, "u_sensor": (u - u_full).clamp_min(0.0),
                        "diss6": dissonance(al_t), "diss5": dissonance(al_t[:, 1:]),
                        "maxp": (al_t / al_t.sum(-1, keepdim=True)).max(-1).values,
                        "p_action": (al_a / al_a.sum(-1, keepdim=True))[:, 1],
                        "joint_task": oJ["task"].float()}
                if uni:
                    disc = [rho32[:, j:j + 1] * eu_t[m] + 1.0 for j, m in enumerate(MODALITIES)]
                    diag["conflict"] = degree_of_conflict(disc, a32)
                    diag["uni_task"] = torch.stack([uni[m]["task"].float() for m in MODALITIES], dim=1)
                else:
                    diag["conflict"] = torch.zeros_like(u)
                out["diag"] = diag
        return out


# ============================================================================
# Registry helpers
# ============================================================================
V4_VARIANTS: Dict[str, V4Spec] = {
    "V4": V4Spec("V4"),
    "V4_HingeRel": V4Spec("V4_HingeRel", rel_loss="hinge"),
    "V4_E2E": V4Spec("V4_E2E", rel_loss="none", detach_rel=False),
    "V4_NoDiscount": V4Spec("V4_NoDiscount", discount=False),
    "V4_StdPool": V4Spec("V4_StdPool", pool="std"),
    "V4_NoCtx": V4Spec("V4_NoCtx", rel_context=False),
    "V4_JointOnly": V4Spec("V4_JointOnly", use_unimodal=False),
}


def build_baseline(kind: str, mods: Sequence[str], dims: Dict[str, int]) -> nn.Module:
    if kind == "early":
        return EarlyFusionModel(mods, dims)
    if kind == "late":
        return BaselineModel(mods, "concat", dims, late=True)
    return BaselineModel(mods, kind, dims)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


__all__ = [n for n in dir() if not n.startswith("_")]
