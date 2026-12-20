"""Causal layer-linearization & analytical circuit dissection for hyperbolic_poincare and mexican_hat_pair."""

from __future__ import annotations

import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from exotic_norms import ExoticModArithModel


def linearize(z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Replace activation h = act(z) with its per-neuron best linear fit alpha * z + beta."""
    zm = z.mean(0, keepdim=True)
    hm = h.mean(0, keepdim=True)
    alpha = ((z - zm) * (h - hm)).sum(0, keepdim=True) / ((z - zm).pow(2).sum(0, keepdim=True) + 1e-12)
    return hm + alpha * (z - zm)


def poly_split(z_np: np.ndarray, h_np: np.ndarray) -> tuple[float, float, float]:
    """Decompose activation variance into linear, quadratic, and higher-order components."""
    lin_e = quad_e = hi_e = 0.0
    for i in range(z_np.shape[1]):
        zi = z_np[:, i]
        hi = h_np[:, i] - h_np[:, i].mean()
        if np.var(hi) < 1e-10:
            continue
        zc = zi - zi.mean()
        X_l = zc[:, None]
        p_l = X_l @ np.linalg.lstsq(X_l, hi, rcond=None)[0]
        X_q = np.column_stack([zc, zc ** 2 - np.mean(zc ** 2)])
        p_q = X_q @ np.linalg.lstsq(X_q, hi, rcond=None)[0]
        lin_e += float(np.sum(p_l ** 2))
        quad_e += float(np.sum((p_q - p_l) ** 2))
        hi_e += float(np.sum((hi - p_q) ** 2))
    tot = lin_e + quad_e + hi_e + 1e-12
    return lin_e / tot * 100, quad_e / tot * 100, hi_e / tot * 100


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    ckpt_dir = os.path.join(base, "results", "checkpoints_exotic_mod59")
    a_g = torch.arange(59).repeat_interleave(59)
    b_g = torch.arange(59).repeat(59)
    y_g = (a_g + b_g) % 59

    # 1. Hyperbolic Poincare
    mh = ExoticModArithModel("hyperbolic_poincare", mod=59)
    mh.load_state_dict(torch.load(os.path.join(ckpt_dir, "hyperbolic_poincare.pt"), map_location="cpu", weights_only=True))
    mh.eval()
    with torch.no_grad():
        x = torch.cat([mh.embed_tokens()[a_g], mh.embed_tokens()[b_g]], dim=-1)
        z1 = mh.fc1(x)
        h1 = F.gelu(z1)
        h1_lin = linearize(z1, h1)
        h1_quad = 0.5 * z1 + (1.0 / math.sqrt(2 * math.pi)) * z1.pow(2)
        z2 = mh.fc2(h1)
        h2_pre = F.gelu(z2)
        h2_lin = linearize(z2, h2_pre)
        z2_q = mh.fc2(h1_quad)
        h2_both = linearize(z2_q, F.gelu(z2_q))

        acc_lin1 = (mh.decode(mh._to_poincare(F.gelu(mh.fc2(h1_lin)))).argmax(-1) == y_g).float().mean().item() * 100
        acc_quad1 = (mh.decode(mh._to_poincare(F.gelu(mh.fc2(h1_quad)))).argmax(-1) == y_g).float().mean().item() * 100
        acc_lin2 = (mh.decode(mh._to_poincare(h2_lin)).argmax(-1) == y_g).float().mean().item() * 100
        acc_both = (mh.decode(mh._to_poincare(h2_both)).argmax(-1) == y_g).float().mean().item() * 100
        l1, q1, hi1 = poly_split(z1.numpy(), h1.numpy())
        print(f"HYPERBOLIC : GeLU_1 poly=({l1:.1f}% lin, {q1:.1f}% quad, {hi1:.1f}% hi) | Lin1={acc_lin1:.1f}% | Quad1={acc_quad1:.1f}% | Lin2={acc_lin2:.1f}% | Quad1+Lin2={acc_both:.1f}%")

    # 2. Mexican-Hat Pairwise
    mm = ExoticModArithModel("mexican_hat_pair", mod=59)
    mm.load_state_dict(torch.load(os.path.join(ckpt_dir, "mexican_hat_pair.pt"), map_location="cpu", weights_only=True))
    mm.eval()
    with torch.no_grad():
        E = mm.embed_tokens().numpy()
        Ec = E - E.mean(0, keepdims=True)
        Ef = np.fft.rfft(Ec, axis=0)
        fe = np.sum(np.abs(Ef) ** 2, axis=1)
        fe[0] = 0
        top5 = np.argsort(fe)[::-1][:5]
        Ef_5 = np.zeros_like(Ef)
        Ef_5[top5] = Ef[top5]
        E_top5 = np.fft.irfft(Ef_5, n=59, axis=0)
        E_pad = Ec - E_top5
        Wa, Wb = mm.fc1.weight[:, :32].numpy(), mm.fc1.weight[:, 32:].numpy()
        v5 = float(np.sum((E_top5 @ Wa.T) ** 2) + np.sum((E_top5 @ Wb.T) ** 2))
        vp = float(np.sum((E_pad @ Wa.T) ** 2) + np.sum((E_pad @ Wb.T) ** 2))

        x = torch.cat([mm.embed_tokens()[a_g], mm.embed_tokens()[b_g]], dim=-1)
        z1 = mm.fc1(x)
        h1 = F.gelu(z1)
        h1_lin = linearize(z1, h1)
        z2 = mm.fc2(h1)
        h2 = F.gelu(z2)
        h2_lin = linearize(z2, h2)

        acc_lin1 = (mm.decode(F.gelu(mm.fc2(h1_lin))).argmax(-1) == y_g).float().mean().item() * 100
        acc_lin2 = (mm.decode(h2_lin).argmax(-1) == y_g).float().mean().item() * 100
        l1, q1, hi1 = poly_split(z1.numpy(), h1.numpy())
        l2, q2, hi2 = poly_split(z2.numpy(), h2.numpy())
        print(f"MEXICAN HAT: fc1 input energy=({v5/(v5+vp)*100:.1f}% top-5 Fourier, {vp/(v5+vp)*100:.1f}% 22D pad) | GeLU_1=({l1:.1f}% lin, {q1:.1f}% quad) | GeLU_2=({l2:.1f}% lin, {q2:.1f}% quad) | Lin1={acc_lin1:.1f}% | Lin2={acc_lin2:.1f}%")

    # 3. L2 Baseline
    ml = ExoticModArithModel("l2_baseline", mod=59)
    ml.load_state_dict(torch.load(os.path.join(ckpt_dir, "l2_baseline.pt"), map_location="cpu", weights_only=True))
    ml.eval()
    with torch.no_grad():
        x = torch.cat([ml.embed_tokens()[a_g], ml.embed_tokens()[b_g]], dim=-1)
        z1 = ml.hid_norm1(ml.fc1(x))
        h1 = F.gelu(z1)
        h1_lin = linearize(z1, h1)
        z2 = ml.hid_norm2(ml.fc2(h1))
        h2 = F.gelu(z2)
        h2_lin = linearize(z2, h2)
        acc_lin1 = (ml.decode(F.gelu(ml.hid_norm2(ml.fc2(h1_lin)))).argmax(-1) == y_g).float().mean().item() * 100
        acc_lin2 = (ml.decode(h2_lin).argmax(-1) == y_g).float().mean().item() * 100
        print(f"L2 BASELINE: Lin1={acc_lin1:.1f}% | Lin2={acc_lin2:.1f}%")


if __name__ == "__main__":
    main()
