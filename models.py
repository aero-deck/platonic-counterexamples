"""Modular arithmetic models with swappable norms, activations, readouts, and regularizers.

Designed to test the Platonic Representation Hypothesis (PRH) by inducing
geometrically and topologically incompatible representations on the exact same
(a + b) mod n task while preserving a clean shared interface for representation
alignment and model stitching.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LpRMSNorm(nn.Module):
    """Generalized L_p RMS normalization: x / (mean(|x|^p)^(1/p) + eps).

    - p = 2: standard Euclidean RMSNorm (projects onto L2 sphere)
    - p = 1: L1 norm (projects onto cross-polytope / simplex shell)
    - p = 16 (or high p): smooth approximation to L_inf norm (projects onto hypercube shell)
    """

    def __init__(self, dim: int, p: float = 2.0, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.dim = dim
        self.p = float(p)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 2.0:
            norm = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        elif self.p == 1.0:
            norm = x.abs().mean(dim=-1, keepdim=True) + self.eps
        else:
            # Numerically stable L_p norm via max-scaling
            ax = x.abs()
            m = ax.amax(dim=-1, keepdim=True).clamp(min=self.eps)
            scaled = (ax / m).pow(self.p).mean(dim=-1, keepdim=True).pow(1.0 / self.p)
            norm = m * scaled + self.eps
        y = x / norm
        if self.weight is not None:
            y = y * self.weight
        return y


class STESign(nn.Module):
    """Straight-through binary hypercube quantizer: forward=sign(tanh(x)), backward=tanh'(x)."""

    def __init__(self, temp: float = 2.0):
        super().__init__()
        self.temp = temp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        soft = torch.tanh(self.temp * x)
        hard = torch.where(soft >= 0, torch.ones_like(soft), -torch.ones_like(soft))
        return soft + (hard - soft).detach()


def make_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "none":
        return nn.Identity()
    if norm_type == "rms_l2":
        return LpRMSNorm(dim, p=2.0)
    if norm_type == "rms_l1":
        return LpRMSNorm(dim, p=1.0)
    if norm_type == "rms_linf":
        return LpRMSNorm(dim, p=16.0)
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "ste_sign":
        return STESign(temp=2.0)
    raise ValueError(f"Unknown norm_type: {norm_type}")


def apply_act(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "gelu":
        return F.gelu(x)
    if act == "relu":
        return F.relu(x)
    if act == "quad":
        return x * x
    if act == "tanh":
        return torch.tanh(x)
    if act == "silu":
        return F.silu(x)
    raise ValueError(f"Unknown act: {act}")


@dataclass
class ModelConfig:
    name: str
    mod: int = 59
    d_emb: int = 32
    d_hid: int = 256
    emb_norm: str = "rms_l2"
    hid_norm: str = "rms_l2"
    act: str = "gelu"
    combine: str = "concat"  # "concat" | "sum" | "bilinear"
    readout: str = "dot"     # "dot" | "neg_l1" | "neg_linf"
    reg_type: str = "l2"     # "l2" | "l1" | "linf" | "nuclear" | "aniso_l2"
    reg_emb: float = 1e-3
    reg_mlp: float = 3e-4
    lr: float = 3e-3
    steps: int = 4000
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class ModArithModel(nn.Module):
    """3-stage modular arithmetic network: Token Embedding -> Hidden Encoder -> Readout."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.mod, cfg.d_emb)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(cfg.d_emb))

        self.emb_norm = make_norm(cfg.emb_norm, cfg.d_emb)

        if cfg.combine == "concat":
            in_dim = 2 * cfg.d_emb
        elif cfg.combine in ("sum", "bilinear"):
            in_dim = cfg.d_emb
        else:
            raise ValueError(f"Unknown combine: {cfg.combine}")

        self.fc1 = nn.Linear(in_dim, cfg.d_hid)
        self.norm1 = make_norm(cfg.hid_norm, cfg.d_hid)
        self.fc2 = nn.Linear(cfg.d_hid, cfg.d_hid)
        self.norm2 = make_norm(cfg.hid_norm, cfg.d_hid)

        if cfg.readout == "dot":
            self.head = nn.Linear(cfg.d_hid, cfg.mod)
        elif cfg.readout in ("neg_l1", "neg_linf"):
            self.prototypes = nn.Parameter(
                torch.randn(cfg.mod, cfg.d_hid) / math.sqrt(cfg.d_hid)
            )
            self.log_temp = nn.Parameter(torch.tensor(0.0))
        else:
            raise ValueError(f"Unknown readout: {cfg.readout}")

    def embed_tokens(self) -> torch.Tensor:
        """Return effective token embedding matrix E of shape (mod, d_emb)."""
        return self.emb_norm(self.emb.weight)

    def encode_h1_from_embeddings(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        """Map token embeddings (ea, eb) -> layer-1 hidden representation h1 of shape (B, d_hid)."""
        if self.cfg.combine == "concat":
            x = torch.cat([ea, eb], dim=-1)
        elif self.cfg.combine == "sum":
            x = ea + eb
        elif self.cfg.combine == "bilinear":
            # Symmetric bilinear + linear interaction
            x = ea * eb + 0.5 * (ea + eb)
        return apply_act(self.norm1(self.fc1(x)), self.cfg.act)

    def encode_h1(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        return self.encode_h1_from_embeddings(E[a], E[b])

    def decode_from_h1(self, h1: torch.Tensor) -> torch.Tensor:
        h2 = apply_act(self.norm2(self.fc2(h1)), self.cfg.act)
        return self.decode(h2)

    def encode_from_embeddings(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        """Map token embeddings (ea, eb) -> final hidden representation h of shape (B, d_hid)."""
        h1 = self.encode_h1_from_embeddings(ea, eb)
        h2 = apply_act(self.norm2(self.fc2(h1)), self.cfg.act)
        return h2

    def encode(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        return self.encode_from_embeddings(E[a], E[b])

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        if self.cfg.readout == "dot":
            return self.head(h)
        temp = self.log_temp.exp().clamp(0.05, 50.0)
        if self.cfg.readout == "neg_l1":
            # Fast exact L1 distance via torch.cdist (~5x faster than 3D broadcast on CPU)
            dist = torch.cdist(h, self.prototypes, p=1.0) / math.sqrt(self.cfg.d_hid)
            return -temp * dist
        if self.cfg.readout == "neg_linf":
            # Smooth L_inf via L_16
            diff = h.unsqueeze(1) - self.prototypes.unsqueeze(0)
            adiff = diff.abs()
            m = adiff.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            dist = m.squeeze(-1) * (adiff / m).pow(16.0).mean(dim=-1).pow(1.0 / 16.0)
            return -temp * dist * math.sqrt(self.cfg.d_hid)
        raise ValueError(f"Unknown readout: {self.cfg.readout}")

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(a, b))


def compute_regularization(model: ModArithModel) -> torch.Tensor:
    """Compute norm-specific regularization loss."""
    cfg = model.cfg
    E = model.embed_tokens()
    E_raw = model.emb.weight

    mlp_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("emb.") and p.ndim >= 2
    ]
    mlp_l2 = sum(p.pow(2).sum() for p in mlp_params)

    if cfg.reg_type == "l2":
        return cfg.reg_emb * E_raw.pow(2).sum() + cfg.reg_mlp * mlp_l2

    if cfg.reg_type == "l1":
        mlp_l1 = sum(p.abs().sum() for p in mlp_params)
        return cfg.reg_emb * E_raw.abs().sum() + cfg.reg_mlp * mlp_l1

    if cfg.reg_type == "smooth_l1":
        # Charbonnier L1 sqrt(w^2 + 1e-8): avoids CPU denormal slowdown while preserving L1 sparsity
        mlp_l1 = sum(torch.sqrt(p.pow(2) + 1e-8).sum() for p in mlp_params)
        return cfg.reg_emb * torch.sqrt(E_raw.pow(2) + 1e-8).sum() + cfg.reg_mlp * mlp_l1

    if cfg.reg_type == "linf":
        # Row-wise smooth L_inf penalty on embeddings (pushes toward hypercube corners)
        # plus L_inf on MLP rows
        def smooth_row_linf(W: torch.Tensor, p: float = 16.0) -> torch.Tensor:
            aw = W.abs()
            m = aw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            return (m.squeeze(-1) * (aw / m).pow(p).sum(dim=-1).pow(1.0 / p)).sum()

        mlp_linf = sum(smooth_row_linf(p) for p in mlp_params)
        return cfg.reg_emb * smooth_row_linf(E_raw) + cfg.reg_mlp * mlp_linf

    if cfg.reg_type == "nuclear":
        # Schatten-1 nuclear norm on token embedding matrix E: sum of singular values
        sv = torch.linalg.svdvals(E)
        return cfg.reg_emb * sv.sum() + cfg.reg_mlp * mlp_l2

    if cfg.reg_type == "aniso_l2":
        # Anisotropic L2: strongly skewed per-coordinate penalty (breaks s*Q, keeps GL(d))
        d_e = E_raw.shape[1]
        scales_e = torch.logspace(-1.0, 2.0, d_e, device=E_raw.device)
        emb_pen = (E_raw.pow(2) * scales_e.unsqueeze(0)).sum()
        # Also anisotropic on fc2 output coordinates (hidden space)
        d_h = model.fc2.weight.shape[0]
        scales_h = torch.logspace(-1.0, 2.0, d_h, device=E_raw.device)
        hid_pen = (model.fc2.weight.pow(2) * scales_h.unsqueeze(1)).sum()
        other_l2 = sum(
            p.pow(2).sum() for name, p in model.named_parameters()
            if not name.startswith("emb.") and not name.startswith("fc2.weight") and p.ndim >= 2
        )
        return cfg.reg_emb * emb_pen + cfg.reg_mlp * (hid_pen + other_l2)

    raise ValueError(f"Unknown reg_type: {cfg.reg_type}")
