"""Exotic norms, non-convex potentials, and non-Euclidean manifolds on modular addition.

Tests a zoo of strange norms and geometric potentials to see:
  1. Which ones still generalize cleanly (>95-100% held-out test accuracy),
  2. How they warp representation geometry & break sQ / W / MLP stitching vs L2,
  3. Whether any spontaneously produce genuinely weird (non-Fourier!) addition mechanisms.

Suites:
  --suite mod59 : 11 exotic geometries on (a + b) mod 59
  --suite mod64 : L2, L1, L_inf, and 6-bit ultrametric/carry readout on (a + b) mod 64
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from metrics import linear_cka, stitch_hidden, geometry_summary
from run_first_pass import make_dataset


# ---------------------------------------------------------------------------
# Exotic Normalization Layers
# ---------------------------------------------------------------------------

class TorusLinf2Norm(nn.Module):
    """Strictly valid convex L_{inf, 2} norm: max over 2D blocks of block L2 norm.
    Extreme points of the unit ball form the flat k-torus (S^1)^k.
    """
    def __init__(self, dim: int, p_smooth: float = 16.0, eps: float = 1e-6):
        super().__init__()
        assert dim % 2 == 0
        self.p = p_smooth
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pairs = x.view(*x.shape[:-1], -1, 2)
        radii = torch.sqrt(pairs.pow(2).sum(dim=-1) + self.eps)  # (..., k)
        m = radii.amax(dim=-1, keepdim=True).clamp(min=self.eps)
        norm = m * (radii / m).pow(self.p).mean(dim=-1, keepdim=True).pow(1.0 / self.p) + self.eps
        return (x / norm) * self.weight


class RandersWindNorm(nn.Module):
    """Asymmetric Randers norm ||x|| = ||x||_2 + v^T x (||v||_2 = wind_strength < 1).
    Breaks antipodal symmetry (-x != x); unit ball is a wind-shifted teardrop/egg.
    """
    def __init__(self, dim: int, wind_strength: float = 0.80, eps: float = 1e-6):
        super().__init__()
        g = torch.Generator().manual_seed(12345 + dim)
        v = torch.randn(dim, generator=g)
        v = v / v.norm() * wind_strength
        self.register_buffer("v", v)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l2 = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + self.eps)
        wind = (x * self.v).sum(dim=-1, keepdim=True)
        # Note: ||x||_2 + v^T x >= (1 - wind_strength) ||x||_2 > 0 everywhere!
        norm = (l2 + wind) / math.sqrt(x.shape[-1]) + self.eps
        return (x / norm) * self.weight


class TropicalOscNorm(nn.Module):
    """Tropical / Hilbert projective oscillation seminorm: max(x) - min(x).
    Smoothly approximated via LogSumExp; invariant to constant shifts (c, c, ..., c).
    """
    def __init__(self, dim: int, beta: float = 8.0, eps: float = 1e-5):
        super().__init__()
        self.beta = beta
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        smax = torch.logsumexp(self.beta * x, dim=-1, keepdim=True) / self.beta
        smin = -torch.logsumexp(-self.beta * x, dim=-1, keepdim=True) / self.beta
        osc = (smax - smin).clamp(min=self.eps)
        # Center by tropical midpoint so vectors stay bounded
        mid = 0.5 * (smax + smin)
        return ((x - mid) / osc) * self.weight


class TopKPermutohedronNorm(nn.Module):
    """Strictly valid Top-k norm ||x||_(k) = sum of top-k largest |x_i|."""
    def __init__(self, dim: int, k: int, eps: float = 1e-6):
        super().__init__()
        self.k = min(k, dim)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top_vals, _ = torch.topk(x.abs(), self.k, dim=-1)
        norm = top_vals.mean(dim=-1, keepdim=True) + self.eps
        return (x / norm) * self.weight


class AstroidQuasiNorm(nn.Module):
    """Non-convex L_p quasi-norm with p = 0.5 (sharp inward-curving astroid spikes)."""
    def __init__(self, dim: int, p: float = 0.5, eps: float = 1e-4):
        super().__init__()
        self.p = p
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Smooth |x| via sqrt(x^2 + eps^2) so gradient stays finite at 0
        ax = torch.sqrt(x.pow(2) + self.eps * self.eps)
        norm = ax.pow(self.p).mean(dim=-1, keepdim=True).pow(1.0 / self.p)
        return (x / norm) * self.weight


class RMSL2Norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


# ---------------------------------------------------------------------------
# Exotic Model Wrapper
# ---------------------------------------------------------------------------

class ExoticModArithModel(nn.Module):
    def __init__(self, variant: str, mod: int = 59, d_emb: int = 32, d_hid: int = 256):
        super().__init__()
        self.variant = variant
        self.mod = mod
        self.d_emb = d_emb
        self.d_hid = d_hid

        self.emb = nn.Embedding(mod, d_emb)
        if variant == "donut_3d":
            # Initialize near the 3D donut of R=2.0, r=0.7
            nn.init.normal_(self.emb.weight, std=1.2)
        elif variant == "orbital_shells":
            nn.init.normal_(self.emb.weight, std=0.6)
        else:
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d_emb))

        self.emb_norm = self._make_norm(variant, d_emb, is_emb=True)
        self.hid_norm1 = self._make_norm(variant, d_hid, is_emb=False)
        self.hid_norm2 = self._make_norm(variant, d_hid, is_emb=False)

        self.fc1 = nn.Linear(2 * d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)

        self.act_name = "relu" if variant in ("donut_3d", "astroid_p05", "l1_mod64") else "gelu"

        if variant == "projective_rp":
            self.prototypes = nn.Parameter(torch.randn(mod, d_hid) / math.sqrt(d_hid))
            self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        elif variant in ("hyperbolic_poincare", "euclidean_proto"):
            self.prototypes = nn.Parameter(torch.randn(mod, d_hid) * 0.15)
            self.log_temp = nn.Parameter(torch.tensor(math.log(4.0)))
        elif variant == "bits6_mod64":
            assert mod == 64
            self.head = nn.Linear(d_hid, 6)  # 6 independent binary bits!
        else:
            self.head = nn.Linear(d_hid, mod)

    def _make_norm(self, variant: str, dim: int, is_emb: bool) -> nn.Module:
        if variant in ("l2_baseline", "l2_mod64", "projective_rp", "bits6_mod64"):
            return RMSL2Norm(dim)
        if variant == "torus_linf2":
            return TorusLinf2Norm(dim)
        if variant == "randers_wind":
            return RandersWindNorm(dim, wind_strength=0.80)
        if variant == "tropical_osc":
            return TropicalOscNorm(dim, beta=6.0)
        if variant == "topk_permutohedron":
            return TopKPermutohedronNorm(dim, k=4 if is_emb else 16)
        if variant == "astroid_p05":
            return AstroidQuasiNorm(dim, p=0.5)
        if variant == "l1_mod64":
            from models import LpRMSNorm
            return LpRMSNorm(dim, p=1.0)
        if variant == "linf_mod64":
            from models import LpRMSNorm
            return LpRMSNorm(dim, p=16.0)
        # donut_3d, mexican_hat_pair, orbital_shells, hyperbolic_poincare: no standard RMSNorm
        return nn.Identity()

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x) if self.act_name == "relu" else F.gelu(x)

    def _to_poincare(self, x: torch.Tensor, max_norm: float = 0.92) -> torch.Tensor:
        n = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        return x / n * (max_norm * torch.tanh(n))

    def embed_tokens(self) -> torch.Tensor:
        E = self.emb_norm(self.emb.weight)
        if self.variant in ("hyperbolic_poincare", "euclidean_proto"):
            return self._to_poincare(E)
        return E

    def encode_h1_from_embeddings(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ea, eb], dim=-1)
        return self._act(self.hid_norm1(self.fc1(x)))

    def encode_h1(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        return self.encode_h1_from_embeddings(E[a], E[b])

    def decode_from_h1(self, h1: torch.Tensor) -> torch.Tensor:
        h2 = self._act(self.hid_norm2(self.fc2(h1)))
        return self.decode(h2)

    def encode_from_embeddings(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        h1 = self.encode_h1_from_embeddings(ea, eb)
        h2 = self._act(self.hid_norm2(self.fc2(h1)))
        if self.variant in ("hyperbolic_poincare", "euclidean_proto"):
            return self._to_poincare(h2)
        return h2

    def encode(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        return self.encode_from_embeddings(E[a], E[b])

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        if self.variant == "projective_rp":
            # Antipodal-invariant RP^{d-1} similarity: |cos(h, u_c)| -> h and -h are identical!
            hn = F.normalize(h, dim=-1)
            un = F.normalize(self.prototypes, dim=-1)
            sim = (hn @ un.T).abs()
            return self.log_temp.exp().clamp(0.5, 40.0) * sim
        if self.variant in ("hyperbolic_poincare", "euclidean_proto"):
            u = self._to_poincare(self.prototypes)
            sq_h = h.pow(2).sum(dim=-1, keepdim=True)      # (B, 1)
            sq_u = u.pow(2).sum(dim=-1).unsqueeze(0)       # (1, mod)
            sq_diff = (sq_h + sq_u - 2.0 * (h @ u.T)).clamp(min=1e-7)
            if self.variant == "euclidean_proto":
                dist = torch.sqrt(sq_diff)
                return -self.log_temp.exp().clamp(0.2, 40.0) * dist
            # Exact Poincaré ball hyperbolic distance
            denom = ((1.0 - sq_h) * (1.0 - sq_u)).clamp(min=1e-5)
            arg = (1.0 + 2.0 * sq_diff / denom).clamp(min=1.0 + 1e-6)
            dist = torch.acosh(arg)
            return -self.log_temp.exp().clamp(0.2, 30.0) * dist
        return self.head(h)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(a, b))

    def predict_classes(self, logits: torch.Tensor) -> torch.Tensor:
        if self.variant == "bits6_mod64":
            bits = (logits > 0).long()
            weights = (2 ** torch.arange(6, device=logits.device)).unsqueeze(0)
            return (bits * weights).sum(dim=-1)
        return logits.argmax(dim=-1)


def compute_exotic_loss_and_reg(model: ExoticModArithModel, a: torch.Tensor, b: torch.Tensor, y: torch.Tensor):
    logits = model(a, b)
    v = model.variant
    if v == "bits6_mod64":
        bits_y = ((y.unsqueeze(1) >> torch.arange(6, device=y.device)) & 1).float()
        task_loss = F.binary_cross_entropy_with_logits(logits, bits_y) * 6.0
    else:
        task_loss = F.cross_entropy(logits, y)

    E_raw = model.emb.weight
    E = model.embed_tokens()
    mlp_params = [p for n, p in model.named_parameters() if not n.startswith("emb.") and p.ndim >= 2]
    mlp_l2 = sum(p.pow(2).sum() for p in mlp_params)

    if v in ("l2_baseline", "l2_mod64", "projective_rp", "hyperbolic_poincare", "euclidean_proto", "bits6_mod64"):
        reg = 1e-3 * E_raw.pow(2).sum() + 3e-4 * mlp_l2

    elif v == "torus_linf2":
        # Row-wise L_{inf, 2} penalty on E_raw + light L2 on MLP
        pairs = E_raw.view(model.mod, -1, 2)
        radii = torch.sqrt(pairs.pow(2).sum(dim=-1) + 1e-6)
        m = radii.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        linf2 = (m.squeeze(-1) * (radii / m).pow(16.0).sum(dim=-1).pow(1.0 / 16.0)).sum()
        reg = 3e-3 * linf2 + 3e-4 * mlp_l2

    elif v == "donut_3d":
        # Hollow 3D donut torus zero-set: ((sqrt(x^2+y^2) - R)^2 + z^2 - r^2)^2 = 0
        R, r = 2.0, 0.7
        rho = torch.sqrt(E_raw[:, 0].pow(2) + E_raw[:, 1].pow(2) + 1e-6)
        donut_eq = (rho - R).pow(2) + E_raw[:, 2].pow(2) - r * r
        donut_pen = donut_eq.pow(2).mean()
        reg = 2.5 * donut_pen + 1.5e-4 * mlp_l2

    elif v == "mexican_hat_pair":
        # User's pairwise ring-zero potential: large if close, 0 at dist=1, large if far!
        pdist = torch.cdist(E_raw, E_raw, p=2.0)
        mask = ~torch.eye(model.mod, dtype=torch.bool, device=E_raw.device)
        d_off = pdist[mask]
        # Asymmetric sharp repulsion near 0 + quadratic bowl around 1: (d - 1)^2 + 0.05 / (d + 0.1)^2
        ring_pen = (d_off - 1.0).pow(2).mean()
        reg = 4.0 * ring_pen + 3e-4 * mlp_l2

    elif v == "orbital_shells":
        # Concentric quantized shells: sin^2(pi * ||e||_2) -> zero at r = 0, 1, 2, 3...
        r_e = torch.sqrt(E_raw.pow(2).sum(dim=-1) + 1e-6)
        # Penalize r=0 collapse slightly while snapping onto integer radii 1, 2, 3...
        shell_pen = torch.sin(math.pi * r_e).pow(2).mean() + 0.1 * F.relu(0.7 - r_e).pow(2).mean()
        reg = 3.0 * shell_pen + 2e-4 * E_raw.pow(2).sum() + 3e-4 * mlp_l2

    elif v == "randers_wind":
        # Asymmetric Randers wind penalty on E_raw
        l2 = torch.sqrt(E_raw.pow(2).sum(dim=-1) + 1e-6)
        wind = (E_raw * model.emb_norm.v).sum(dim=-1)
        reg = 3e-3 * (l2 + wind).sum() + 3e-4 * mlp_l2

    elif v == "tropical_osc":
        smax = torch.logsumexp(6.0 * E_raw, dim=-1) / 6.0
        smin = -torch.logsumexp(-6.0 * E_raw, dim=-1) / 6.0
        reg = 3e-3 * (smax - smin).sum() + 3e-4 * mlp_l2

    elif v == "topk_permutohedron":
        top_e, _ = torch.topk(E_raw.abs(), 4, dim=-1)
        reg = 3e-3 * top_e.sum() + 3e-4 * mlp_l2

    elif v == "astroid_p05":
        # Smooth L_0.5 quasi-norm on E and MLP
        e_p05 = torch.sqrt(E_raw.pow(2) + 1e-6).pow(0.5).sum()
        mlp_p05 = sum(torch.sqrt(p.pow(2) + 1e-6).pow(0.5).sum() for p in mlp_params)
        reg = 4e-3 * e_p05 + 3e-4 * mlp_p05

    elif v == "l1_mod64":
        e_l1 = torch.sqrt(E_raw.pow(2) + 1e-8).sum()
        mlp_l1 = sum(torch.sqrt(p.pow(2) + 1e-8).sum() for p in mlp_params)
        reg = 3e-3 * e_l1 + 4e-4 * mlp_l1

    elif v == "linf_mod64":
        def smooth_row_linf(W):
            aw = W.abs()
            m = aw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            return (m.squeeze(-1) * (aw / m).pow(16.0).sum(dim=-1).pow(1.0 / 16.0)).sum()
        reg = 1.5e-3 * smooth_row_linf(E_raw) + 4e-4 * sum(smooth_row_linf(p) for p in mlp_params)

    else:
        raise ValueError(f"Unknown variant {v}")

    return task_loss, reg, logits


def train_exotic(variant: str, mod: int, data, steps: int = 4500, lr: float = 3e-3, seed: int = 0) -> tuple[ExoticModArithModel, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_emb = 3 if variant == "donut_3d" else 32
    model = ExoticModArithModel(variant, mod=mod, d_emb=d_emb, d_hid=256)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data

    t0 = time.time()
    for _ in range(steps):
        model.train()
        opt.zero_grad()
        tl, reg, _ = compute_exotic_loss_and_reg(model, a_tr, b_tr, y_tr)
        (tl + reg).backward()
        opt.step()
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        tr_acc = (model.predict_classes(model(a_tr, b_tr)) == y_tr).float().mean().item()
        te_acc = (model.predict_classes(model(a_te, b_te)) == y_te).float().mean().item()
        E = model.embed_tokens().numpy()
        H1_te = model.encode_h1(a_te, b_te).numpy()
        H2_te = model.encode(a_te, b_te).numpy()

    # Check geometry constraint satisfaction for exotic potentials!
    extra = ""
    extra_dict = {}
    if variant == "donut_3d":
        rho = np.sqrt(E[:, 0]**2 + E[:, 1]**2)
        tube_r = np.sqrt((rho - 2.0)**2 + E[:, 2]**2)
        extra = f"donut_r={tube_r.mean():.2f}±{tube_r.std():.2f} (target 0.70)"
        extra_dict = {"donut_tube_r_mean": float(tube_r.mean()), "donut_tube_r_std": float(tube_r.std())}
    elif variant == "mexican_hat_pair":
        pd = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
        off = pd[~np.eye(mod, dtype=bool)]
        extra = f"pair_dist={off.mean():.2f}±{off.std():.2f} (min={off.min():.2f})"
        extra_dict = {"pair_dist_mean": float(off.mean()), "pair_dist_std": float(off.std()), "pair_dist_min": float(off.min())}
    elif variant == "orbital_shells":
        radii = np.linalg.norm(E, axis=-1)
        frac_near_int = float(np.mean(np.abs(radii - np.round(radii)) < 0.1))
        unique_shells = sorted(set(int(x) for x in np.round(radii)))
        extra = f"shells={unique_shells} near_int={frac_near_int*100:.0f}%"
        extra_dict = {"shells": unique_shells, "frac_near_int": frac_near_int, "radii_min_max": [float(radii.min()), float(radii.max())]}
    elif variant == "torus_linf2":
        pairs = E.reshape(mod, -1, 2)
        br = np.linalg.norm(pairs, axis=-1)
        cv = float(np.mean(br.std(axis=1) / (br.mean(axis=1) + 1e-8)))
        extra = f"block_radii_cv={cv:.2f} (0=exact flat torus)"
        extra_dict = {"block_radii_cv": cv}
    elif variant in ("hyperbolic_poincare", "euclidean_proto"):
        radii = np.linalg.norm(E, axis=-1)
        extra = f"ball_r={radii.mean():.2f}±{radii.std():.2f}"
        extra_dict = {"ball_r_mean": float(radii.mean()), "ball_r_std": float(radii.std())}

    e_geom = geometry_summary(E)
    h2_geom = geometry_summary(H2_te)
    print(f"[{variant:19s}] tr={tr_acc*100:5.1f}% te={te_acc*100:5.1f}% | E_r={e_geom['eff_rank']:4.1f} H2_r={h2_geom['eff_rank']:5.1f} | {extra} ({elapsed:.1f}s)")
    return model, {
        "variant": variant, "train_acc": tr_acc, "test_acc": te_acc, "elapsed_s": elapsed,
        "e_eff_rank": e_geom["eff_rank"], "h2_eff_rank": h2_geom["eff_rank"],
        "e_l1_l2": e_geom["l1_over_sqrt_d_l2"], "extra": extra_dict,
    }


@torch.no_grad()
def quick_circuit_audit(model: ExoticModArithModel, ref: ExoticModArithModel, data, mod: int) -> dict:
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    E = model.embed_tokens().numpy().astype(np.float64)
    Ec = E - E.mean(axis=0, keepdims=True)
    Ef = np.fft.rfft(Ec, axis=0)
    fe = np.sum(np.abs(Ef) ** 2, axis=1)
    fe[0] = 0.0
    order = np.argsort(fe)[::-1]
    top3_e = float(fe[order[:3]].sum() / (fe.sum() + 1e-12))

    # Causal Fourier ablation on E (K=3, K=8, K=16)
    E_mean = E.mean(axis=0, keepdims=True)
    ablation = {}
    for k in [3, 8, 16]:
        Ef_t = np.zeros_like(Ef)
        Ef_t[0] = Ef[0]
        for idx in order[:k]:
            Ef_t[idx] = Ef[idx]
        E_rec = torch.tensor(np.fft.irfft(Ef_t, n=mod, axis=0) + E_mean, dtype=torch.float32)
        logits = model.decode(model.encode_from_embeddings(E_rec[a_te], E_rec[b_te]))
        ablation[str(k)] = float((model.predict_classes(logits) == y_te).float().mean().item())

    # 2D FFT on H1
    a_g = torch.arange(mod).repeat_interleave(mod)
    b_g = torch.arange(mod).repeat(mod)
    H1 = model.encode_h1(a_g, b_g).numpy().reshape(mod, mod, -1).astype(np.float64)
    Hc = H1 - H1.mean(axis=(0, 1), keepdims=True)
    pw = np.sum(np.abs(np.fft.fft2(Hc, axes=(0, 1))) ** 2, axis=2)
    pw[0, 0] = 0.0
    tot = float(pw.sum()) + 1e-12
    wa, wb = np.arange(mod)[:, None], np.arange(mod)[None, :]
    mask_axes = ((wa == 0) | (wb == 0)) & ~((wa == 0) & (wb == 0))
    mask_sum = (wa == wb) & ~mask_axes & ~((wa == 0) & (wb == 0))
    mask_diff = ((wa + wb) % mod == 0) & ~mask_axes & ~mask_sum & ~((wa == 0) & (wb == 0))
    top10_2d = float(np.sort(pw.ravel())[::-1][:10].sum() / tot)
    diag_frac = float(pw[mask_sum].sum() / tot)
    diff_frac = float(pw[mask_diff].sum() / tot)

    # Stitching vs ref (both H1 and H2, reverse: exotic -> ref)
    h1_cka = linear_cka(model.encode_h1(a_te, b_te), ref.encode_h1(a_te, b_te))
    h2_cka = linear_cka(model.encode(a_te, b_te), ref.encode(a_te, b_te))
    st_h1_sq = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h1")["acc"]
    st_h1_w = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h1")["acc"]
    st_h2_sq = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h2")["acc"]
    st_h2_w = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h2")["acc"]

    out = {
        "e_top3_freq": top3_e,
        "abl_k3": ablation["3"],
        "abl_k8": ablation["8"],
        "abl_k16": ablation["16"],
        "h1_top10_2d": top10_2d,
        "h1_diag": diag_frac,
        "h1_diff": diff_frac,
        "h1_cka_ref": h1_cka,
        "h2_cka_ref": h2_cka,
        "h1_st_sq": st_h1_sq,
        "h1_st_w": st_h1_w,
        "h2_st_sq": st_h2_sq,
        "h2_st_w": st_h2_w,
    }

    # On mod 64, also probe H1 for per-bit carries c_0..c_4 and 2-adic distance correlation!
    if mod == 64:
        # 2-adic distance on Z_64: d_2(a, b) = 2^{-v_2(a-b)}
        idx = np.arange(64)
        diff = np.abs(idx[:, None] - idx[None, :])
        d2 = np.zeros((64, 64))
        for i in range(64):
            for j in range(64):
                if i == j:
                    continue
                x = int(diff[i, j])
                v2 = (x & -x).bit_length() - 1
                d2[i, j] = 2.0 ** (-v2)
        e_dist = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
        off = ~np.eye(64, dtype=bool)
        corr_2adic = float(np.corrcoef(e_dist[off], d2[off])[0, 1])

        # Probe H1 linearly for carry bits c_0..c_4 of a + b (and bit-wise parity)
        H1_tr = model.encode_h1(a_tr, b_tr).numpy().astype(np.float64)
        H1_te = model.encode_h1(a_te, b_te).numpy().astype(np.float64)
        mu = H1_tr.mean(0, keepdims=True)
        Xtr, Xte = H1_tr - mu, H1_te - mu
        proj = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T)
        an_tr, bn_tr = a_tr.numpy(), b_tr.numpy()
        an_te, bn_te = a_te.numpy(), b_te.numpy()
        carry_accs = []
        for bit in range(5):
            # carry out of bit `bit` = ((a mod 2^(bit+1)) + (b mod 2^(bit+1))) >= 2^(bit+1)
            mask = (1 << (bit + 1)) - 1
            ctr = ((an_tr & mask) + (bn_tr & mask) >= (1 << (bit + 1))).astype(float)
            cte = ((an_te & mask) + (bn_te & mask) >= (1 << (bit + 1))).astype(float)
            w = proj @ (2.0 * ctr - 1.0)
            acc = float(np.mean((Xte @ w >= 0.0) == (cte > 0.5)))
            carry_accs.append(round(acc * 100, 1))
        out["corr_2adic_dist"] = corr_2adic
        out["carry_bit_accs"] = carry_accs

    return out


def run_suite(suite: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    if suite == "mod59":
        mod = 59
        variants = [
            ("l2_baseline", 4500, 3e-3, 0),
            ("torus_linf2", 4500, 3e-3, 1),
            ("donut_3d", 6000, 5e-3, 2),
            ("mexican_hat_pair", 5000, 3e-3, 3),
            ("orbital_shells", 5000, 3e-3, 4),
            ("randers_wind", 4500, 3e-3, 5),
            ("tropical_osc", 4500, 3e-3, 6),
            ("topk_permutohedron", 4500, 3e-3, 7),
            ("astroid_p05", 5000, 3e-3, 8),
            ("projective_rp", 5000, 3e-3, 9),
            ("hyperbolic_poincare", 5000, 3e-3, 10),
            ("euclidean_proto", 5000, 3e-3, 11),
        ]
        ref_name = "l2_baseline"
    else:
        mod = 64
        variants = [
            ("l2_mod64", 4500, 3e-3, 0),
            ("l1_mod64", 4500, 3e-3, 1),
            ("linf_mod64", 5000, 3e-3, 2),
            ("bits6_mod64", 4500, 3e-3, 3),
        ]
        ref_name = "l2_mod64"

    data = make_dataset(mod)
    ckpt_dir = os.path.join(out_dir, f"checkpoints_exotic_{suite}")
    os.makedirs(ckpt_dir, exist_ok=True)

    print(f"=== Running Exotic Suite: {suite} (mod={mod}, {len(variants)} models) ===")
    models, infos = {}, {}
    for v, steps, lr, seed in variants:
        m, info = train_exotic(v, mod, data, steps=steps, lr=lr, seed=seed)
        models[v] = m
        infos[v] = info
        torch.save(m.state_dict(), os.path.join(ckpt_dir, f"{v}.pt"))

    ref = models[ref_name]
    results = {"suite": suite, "mod": mod, "models": {}}

    print(f"\n=== Circuit Audit & Stitching vs {ref_name} ({suite}) ===")
    hdr = (
        f"{'Variant':19s} | {'Test':>5s} | {'E_r':>4s} | {'H2_r':>5s} | {'Abl3':>5s} | {'Abl8':>5s} | {'Abl16':>5s} | "
        f"{'Diag':>5s} | {'Diff':>5s} | {'H1(sQ/W)':>10s} | {'H2(sQ/W)':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for v, _, _, _ in variants:
        aud = quick_circuit_audit(models[v], ref, data, mod)
        results["models"][v] = {"train": infos[v], "audit": aud}
        h1s = f"{aud['h1_st_sq']*100:4.0f}/{aud['h1_st_w']*100:3.0f}%"
        h2s = f"{aud['h2_st_sq']*100:4.0f}/{aud['h2_st_w']*100:3.0f}%"
        extra_str = ""
        if mod == 64:
            extra_str = f" | 2adic_r={aud['corr_2adic_dist']:+.2f} carries={aud['carry_bit_accs']}"
        print(
            f"{v:19s} | {infos[v]['test_acc']*100:4.1f}% | {infos[v]['e_eff_rank']:4.1f} | {infos[v]['h2_eff_rank']:5.1f} | "
            f"{aud['abl_k3']*100:4.0f}% | {aud['abl_k8']*100:4.0f}% | {aud['abl_k16']*100:4.0f}% | "
            f"{aud['h1_diag']*100:4.0f}% | {aud['h1_diff']*100:4.0f}% | {h1s:>10s} | {h2s:>10s}{extra_str}"
        )

    json_path = os.path.join(out_dir, f"exotic_{suite}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {json_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=str, required=True, choices=["mod59", "mod64"])
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()
    run_suite(args.suite, args.out_dir)


if __name__ == "__main__":
    main()
