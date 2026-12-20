"""Deep mechanistic circuitry audit for PRH counterexample models on (a + b) mod n.

Separates mere coordinate/metric distortion from genuine algorithmic divergence via:
  1. 1D/2D Discrete Fourier Transform decomposition (diagonal sum vs anti-diag diff vs broadband)
  2. Causal Fourier-truncation ablation curve (keeping only top-K embedding frequencies)
  3. Smoking-gun intermediate variable probes on h1:
       - target sum (a + b) mod p
       - difference (a - b) mod p  (Pizza vs Clock)
       - wrap/carry bit I((ka mod p) + (kb mod p) >= p)  (1D Sawtooth vs Fourier Circle)
       - sum-invariance R^2 (fraction of variance determined solely by a + b mod p)
  4. Causal L0 neuron sparsity & minimal sub-circuit size (>= 95% test accuracy)
  5. Nonlinear MLP stitching vs Linear W vs Scaling+Rotation (sQ) on h1 and h2
  6. Visual circuit gallery: 59x59 neuron activation grids, 2D DFT spectra, ablation curves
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

from models import ModelConfig, ModArithModel, compute_regularization
from metrics import (
    linear_cka,
    stitch_hidden,
    geometry_summary,
)
from run_first_pass import make_dataset


def audit_configs(mod: int) -> list[ModelConfig]:
    return [
        ModelConfig(
            name="l2_gelu", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", combine="concat",
            readout="dot", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4,
            lr=3e-3, steps=4500, seed=0,
        ),
        ModelConfig(
            name="bilinear_clock", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", combine="bilinear",
            readout="dot", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4,
            lr=3e-3, steps=4500, seed=1,
        ),
        ModelConfig(
            name="nuclear_relu", mod=mod, d_emb=32, d_hid=256,
            emb_norm="none", hid_norm="none", act="relu", combine="concat",
            readout="dot", reg_type="nuclear", reg_emb=0.08, reg_mlp=2e-4,
            lr=3e-3, steps=4500, seed=2,
        ),
        ModelConfig(
            name="l1_polytope", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l1", hid_norm="rms_l1", act="relu", combine="concat",
            readout="dot", reg_type="smooth_l1", reg_emb=3e-3, reg_mlp=5e-4,
            lr=3e-3, steps=4500, seed=3,
        ),
        ModelConfig(
            name="linf_gelu", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_linf", hid_norm="rms_linf", act="gelu", combine="concat",
            readout="dot", reg_type="linf", reg_emb=1e-3, reg_mlp=3e-4,
            lr=3e-3, steps=5000, seed=4,
        ),
        ModelConfig(
            name="line_1d_relu", mod=mod, d_emb=1, d_hid=256,
            emb_norm="none", hid_norm="none", act="relu", combine="sum",
            readout="dot", reg_type="l2", reg_emb=2e-4, reg_mlp=2e-4,
            lr=1.5e-2, steps=16000, seed=2,
        ),
    ]


def train_or_load(cfg: ModelConfig, data, ckpt_dir: str, device: torch.device, retrain: bool = False) -> tuple[ModArithModel, dict]:
    ckpt_path = os.path.join(ckpt_dir, f"{cfg.name}.pt")
    a_tr, b_tr, y_tr, a_te, b_te, y_te = [t.to(device) for t in data]
    model = ModArithModel(cfg).to(device)

    if os.path.exists(ckpt_path) and not retrain:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        elapsed = 0.0
    else:
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        model = ModArithModel(cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr * 0.08)
            if cfg.name == "line_1d_relu"
            else None
        )
        t0 = time.time()
        for step in range(1, cfg.steps + 1):
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(a_tr, b_tr), y_tr) + compute_regularization(model)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
        elapsed = time.time() - t0
        torch.save(model.state_dict(), ckpt_path)

    model.eval()
    with torch.no_grad():
        tr_acc = (model(a_tr, b_tr).argmax(-1) == y_tr).float().mean().item()
        te_acc = (model(a_te, b_te).argmax(-1) == y_te).float().mean().item()
    print(f"[{cfg.name:15s}] train={tr_acc*100:5.1f}% test={te_acc*100:5.1f}% ({elapsed:.1f}s)")
    return model, {"train_acc": tr_acc, "test_acc": te_acc, "elapsed_s": elapsed}


@torch.no_grad()
def fourier_audit(model: ModArithModel, mod: int, a_te: torch.Tensor, b_te: torch.Tensor, y_te: torch.Tensor) -> dict:
    """1D embedding DFT, causal top-K Fourier truncation ablation, and 2D hidden DFT decomposition."""
    device = a_te.device
    E = model.embed_tokens().detach().cpu().numpy().astype(np.float64)  # (p, d_emb)
    Ec = E - E.mean(axis=0, keepdims=True)
    # 1D real FFT along token axis (length p//2 + 1)
    Ef = np.fft.rfft(Ec, axis=0)
    freq_energy = np.sum(np.abs(Ef) ** 2, axis=1)
    freq_energy[0] = 0.0  # exclude DC
    total_e = float(np.sum(freq_energy)) + 1e-12
    order = np.argsort(freq_energy)[::-1]  # frequency indices sorted by energy
    top3_energy = float(np.sum(freq_energy[order[:3]]) / total_e)
    top5_energy = float(np.sum(freq_energy[order[:5]]) / total_e)

    # Causal Fourier-truncation ablation on E: keep only DC + top-K frequencies
    k_grid = [1, 2, 3, 5, 8, 12, 20, mod // 2]
    ablation_curve = {}
    E_mean = E.mean(axis=0, keepdims=True)
    for k in k_grid:
        keep = set(order[:k].tolist())
        Ef_trunc = np.zeros_like(Ef)
        Ef_trunc[0] = Ef[0]
        for idx in keep:
            Ef_trunc[idx] = Ef[idx]
        E_rec = np.fft.irfft(Ef_trunc, n=mod, axis=0) + E_mean
        E_t = torch.tensor(E_rec, dtype=torch.float32, device=device)
        logits = model.decode(model.encode_from_embeddings(E_t[a_te], E_t[b_te]))
        acc = (logits.argmax(-1) == y_te).float().mean().item()
        ablation_curve[str(k)] = float(acc)

    # 2D DFT of h1 and h2 over the full p x p grid
    a_grid = torch.arange(mod, device=device).repeat_interleave(mod)
    b_grid = torch.arange(mod, device=device).repeat(mod)
    H1 = model.encode_h1(a_grid, b_grid).detach().cpu().numpy().reshape(mod, mod, -1).astype(np.float64)
    H2 = model.encode(a_grid, b_grid).detach().cpu().numpy().reshape(mod, mod, -1).astype(np.float64)

    def analyze_2d_fft(H: np.ndarray) -> tuple[dict, np.ndarray]:
        Hc = H - H.mean(axis=(0, 1), keepdims=True)
        Hf = np.fft.fft2(Hc, axes=(0, 1))
        power = np.sum(np.abs(Hf) ** 2, axis=2)  # (p, p)
        power[0, 0] = 0.0
        tot = float(np.sum(power)) + 1e-12

        # Top-10 2D frequency pairs (note conjugate symmetry: 5 conjugate pairs = 10 entries)
        flat_sorted = np.sort(power.ravel())[::-1]
        top10_frac = float(np.sum(flat_sorted[:10]) / tot)
        top20_frac = float(np.sum(flat_sorted[:20]) / tot)

        # Decompose into sum diagonal (wa == wb), diff anti-diag (wa == -wb mod p), axes, off-diag
        wa = np.arange(mod)[:, None]
        wb = np.arange(mod)[None, :]
        mask_axes = ((wa == 0) | (wb == 0)) & ~((wa == 0) & (wb == 0))
        mask_sum = (wa == wb) & ~mask_axes & ~((wa == 0) & (wb == 0))
        mask_diff = ((wa + wb) % mod == 0) & ~mask_axes & ~mask_sum & ~((wa == 0) & (wb == 0))
        mask_other = ~(mask_axes | mask_sum | mask_diff | ((wa == 0) & (wb == 0)))

        # Sum-invariance R^2: fraction of activation variance explained by (a+b) mod p alone
        y_grid = (np.arange(mod)[:, None] + np.arange(mod)[None, :]) % mod
        H_flat = Hc.reshape(-1, Hc.shape[-1])
        y_flat = y_grid.ravel()
        class_means = np.zeros((mod, Hc.shape[-1]))
        for c in range(mod):
            class_means[c] = H_flat[y_flat == c].mean(axis=0)
        var_explained = float(np.sum((class_means[y_flat]) ** 2) / (np.sum(H_flat ** 2) + 1e-12))

        stats = {
            "top10_2d_fft_frac": top10_frac,
            "top20_2d_fft_frac": top20_frac,
            "diag_sum_frac": float(np.sum(power[mask_sum]) / tot),
            "antidiag_diff_frac": float(np.sum(power[mask_diff]) / tot),
            "axes_frac": float(np.sum(power[mask_axes]) / tot),
            "broadband_other_frac": float(np.sum(power[mask_other]) / tot),
            "sum_invariance_r2": var_explained,
        }
        return stats, np.fft.fftshift(power)

    h1_fft_stats, h1_fft_map = analyze_2d_fft(H1)
    h2_fft_stats, _ = analyze_2d_fft(H2)

    # Check 1D linear-order correlation on embeddings (detects 1D ordered line, even permuted by k)
    # Project E onto top PC1 and check max |corr(pc1, (k*a mod p))|
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    pc1 = Ec @ Vt[0]
    a_idx = np.arange(mod)
    best_line_corr = 0.0
    best_line_k = 1
    for k in range(1, mod // 2 + 1):
        ord_vals = ((k * a_idx) % mod).astype(np.float64)
        # Also test cyclic shifts of the cut point!
        for shift in range(0, mod, 3):
            shifted = ((k * a_idx + shift) % mod).astype(np.float64)
            c_val = abs(float(np.corrcoef(pc1, shifted)[0, 1]))
            if c_val > best_line_corr:
                best_line_corr = c_val
                best_line_k = k

    return {
        "emb_top3_freq_energy": top3_energy,
        "emb_top5_freq_energy": top5_energy,
        "emb_dominant_freqs": [int(x) for x in order[:5]],
        "emb_pc1_line_corr": best_line_corr,
        "emb_pc1_line_k": int(best_line_k),
        "ablation_curve": ablation_curve,
        "h1_fft": h1_fft_stats,
        "h2_fft": h2_fft_stats,
        "_H1_grid": H1,
        "_H2_grid": H2,
        "_h1_fft_map": h1_fft_map,
    }


def _ridge_probe_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_classes: int, alpha: float = 1.0) -> float:
    mu = X_tr.mean(axis=0, keepdims=True)
    Xtr = X_tr - mu
    Xte = X_te - mu
    Y_oh = np.eye(n_classes)[y_tr]
    d = Xtr.shape[1]
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(d), Xtr.T @ Y_oh)
    preds = (Xte @ W).argmax(axis=1)
    return float(np.mean(preds == y_te))


@torch.no_grad()
def latent_variable_probes(model: ModArithModel, data, mod: int) -> dict:
    """Probe h1 linearly (on held-out test pairs) for sum, diff, and wrap/carry bit."""
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    H1_tr = model.encode_h1(a_tr, b_tr).detach().cpu().numpy().astype(np.float64)
    H1_te = model.encode_h1(a_te, b_te).detach().cpu().numpy().astype(np.float64)

    a_tr_n, b_tr_n = a_tr.cpu().numpy(), b_tr.cpu().numpy()
    a_te_n, b_te_n = a_te.cpu().numpy(), b_te.cpu().numpy()
    y_tr_n, y_te_n = y_tr.cpu().numpy(), y_te.cpu().numpy()

    sum_acc = _ridge_probe_acc(H1_tr, y_tr_n, H1_te, y_te_n, mod)
    diff_tr = (a_tr_n - b_tr_n) % mod
    diff_te = (a_te_n - b_te_n) % mod
    diff_acc = _ridge_probe_acc(H1_tr, diff_tr, H1_te, diff_te, mod)

    # Canonical carry/wrap bit I(a + b >= mod)
    carry_tr = (a_tr_n + b_tr_n >= mod).astype(int)
    carry_te = (a_te_n + b_te_n >= mod).astype(int)
    carry_raw = _ridge_probe_acc(H1_tr, carry_tr, H1_te, carry_te, 2, alpha=10.0)

    # Automorphism-invariant carry bit: max over k in 1..(mod//2) of I((ka mod p) + (kb mod p) >= p)
    # Precompute Cholesky/solve matrix once for speed!
    mu = H1_tr.mean(axis=0, keepdims=True)
    Xtr = H1_tr - mu
    Xte = H1_te - mu
    d = Xtr.shape[1]
    proj_mat = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(d), Xtr.T)  # (d, N_tr)

    best_carry_acc = 0.0
    best_carry_k = 1
    for k in range(1, mod // 2 + 1):
        ctr = (((k * a_tr_n) % mod) + ((k * b_tr_n) % mod) >= mod).astype(int)
        cte = (((k * a_te_n) % mod) + ((k * b_te_n) % mod) >= mod).astype(int)
        # Binary target in {-1, +1}
        t_tr = 2.0 * ctr - 1.0
        w = proj_mat @ t_tr
        pred = (Xte @ w >= 0.0).astype(int)
        acc = float(np.mean(pred == cte))
        acc = max(acc, 1.0 - acc)  # sign flip symmetry
        if acc > best_carry_acc:
            best_carry_acc = acc
            best_carry_k = k

    return {
        "h1_probe_sum_acc": sum_acc,
        "h1_probe_diff_acc": diff_acc,
        "h1_probe_carry_raw_acc": carry_raw,
        "h1_probe_carry_aut_max_acc": best_carry_acc,
        "h1_probe_carry_best_k": int(best_carry_k),
    }


@torch.no_grad()
def sparsity_and_pruning_audit(model: ModArithModel, a_te: torch.Tensor, b_te: torch.Tensor, y_te: torch.Tensor) -> dict:
    """Measure active L0 neuron count and minimal causal sub-circuit size (>= 95% test acc)."""
    H1 = model.encode_h1(a_te, b_te)  # (N, d_hid)
    H2 = model.encode(a_te, b_te)

    def layer_stats(H: torch.Tensor, decode_fn):
        stds = H.std(dim=0)
        max_std = stds.max().item() + 1e-12
        alive = int((stds > 1e-3 * max_std).sum().item())
        # Activation locality: for ReLU/positive or abs magnitude, fraction of inputs where |h_i| > 0.2 max|h_i|
        h_abs = H.abs()
        h_max = h_abs.amax(dim=0, keepdim=True).clamp(min=1e-8)
        active_frac = float((h_abs > 0.2 * h_max).float().mean().item())

        # Minimal causal neuron count: keep top-m neurons by std, zero the rest
        order = torch.argsort(stds, descending=True)
        d = H.shape[1]
        min_for_95 = d
        for m in [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256]:
            if m > d:
                continue
            mask = torch.zeros(d, device=H.device)
            mask[order[:m]] = 1.0
            logits = decode_fn(H * mask.unsqueeze(0))
            acc = (logits.argmax(-1) == y_te).float().mean().item()
            if acc >= 0.95:
                min_for_95 = m
                break
        return {"alive_neurons": alive, "min_neurons_95acc": min_for_95, "active_input_frac": active_frac}

    return {
        "h1": layer_stats(H1, model.decode_from_h1),
        "h2": layer_stats(H2, model.decode),
    }


def nonlinear_mlp_stitch(
    model_a: ModArithModel,
    model_b: ModArithModel,
    data,
    layer: str = "h1",
    steps: int = 800,
) -> float:
    """Fit a 2-layer nonlinear MLP stitcher f(H_A) -> H_B on train pairs; evaluate test accuracy."""
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    device = a_tr.device
    with torch.no_grad():
        if layer == "h1":
            Ha_tr, Hb_tr = model_a.encode_h1(a_tr, b_tr), model_b.encode_h1(a_tr, b_tr)
            Ha_te = model_a.encode_h1(a_te, b_te)
            dec_b = model_b.decode_from_h1
        else:
            Ha_tr, Hb_tr = model_a.encode(a_tr, b_tr), model_b.encode(a_tr, b_tr)
            Ha_te = model_a.encode(a_te, b_te)
            dec_b = model_b.decode

    d_in, d_out = Ha_tr.shape[1], Hb_tr.shape[1]
    torch.manual_seed(0)
    stitcher = nn.Sequential(
        nn.Linear(d_in, 256),
        nn.GELU(),
        nn.Linear(256, d_out),
    ).to(device)
    opt = torch.optim.Adam(stitcher.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(stitcher(Ha_tr), Hb_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        logits = dec_b(stitcher(Ha_te))
        return float((logits.argmax(-1) == y_te).float().mean().item())


def plot_circuit_gallery(names: list[str], audits: dict, probes: dict, pruning: dict, mod: int, out_path: str):
    n_m = len(names)
    fig = plt.figure(figsize=(3.1 * n_m, 11.2), facecolor="#faf9f6")
    gs = fig.add_gridspec(3, n_m, height_ratios=[1.05, 1.05, 1.15], hspace=0.42, wspace=0.28)

    # Row 0: Top-variance H1 neuron 59x59 activation grid h_i(a, b)
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[0, i])
        H1 = audits[nm]["_H1_grid"]
        top_idx = int(np.argmax(H1.std(axis=(0, 1))))
        grid = H1[:, :, top_idx]
        im = ax.imshow(grid, cmap="RdBu_r", origin="lower", aspect="equal")
        r2s = audits[nm]["h1_fft"]["sum_invariance_r2"]
        ax.set_title(f"{nm}\nTop H1 neuron (sum R²={r2s:.2f})", fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("Row 1: H1(a, b) Grid", fontsize=9, fontweight="bold")

    # Row 1: Log 2D DFT magnitude spectrum of H1 (centered at DC)
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[1, i])
        fft_map = audits[nm]["_h1_fft_map"]
        ax.imshow(np.log10(fft_map + 1e-6), cmap="magma", origin="lower", aspect="equal")
        t10 = audits[nm]["h1_fft"]["top10_2d_fft_frac"] * 100
        d_sum = audits[nm]["h1_fft"]["diag_sum_frac"] * 100
        ax.set_title(f"2D DFT (top10={t10:.0f}%, diag={d_sum:.0f}%)", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("Row 2: H1 2D FFT", fontsize=9, fontweight="bold")

    # Row 2: 3 comparative mechanistic panels
    sub = gs[2, :].subgridspec(1, 3, wspace=0.32)

    # Panel 2A: Causal Fourier-Truncation Ablation Curves
    ax_ab = fig.add_subplot(sub[0, 0])
    ks = [1, 2, 3, 5, 8, 12, 20, mod // 2]
    for nm in names:
        ys = [audits[nm]["ablation_curve"][str(k)] * 100 for k in ks]
        ax_ab.plot(ks, ys, marker="o", linewidth=2.0, markersize=4, label=nm)
    ax_ab.set_xlabel("Top-K Embedding Fourier Modes Kept", fontsize=9)
    ax_ab.set_ylabel("Held-Out Test Acc (%)", fontsize=9)
    ax_ab.set_title("A. Causal Fourier Truncation Ablation", fontsize=10, fontweight="bold")
    ax_ab.set_ylim(-3, 106)
    ax_ab.grid(True, alpha=0.3)
    ax_ab.legend(fontsize=7.5, loc="lower right")

    # Panel 2B: Smoking-Gun Intermediate Probes on H1
    ax_pr = fig.add_subplot(sub[0, 1])
    x = np.arange(n_m)
    w = 0.25
    sum_p = [probes[nm]["h1_probe_sum_acc"] * 100 for nm in names]
    diff_p = [probes[nm]["h1_probe_diff_acc"] * 100 for nm in names]
    carry_p = [probes[nm]["h1_probe_carry_aut_max_acc"] * 100 for nm in names]
    ax_pr.bar(x - w, sum_p, w, label="Sum (a+b mod p)")
    ax_pr.bar(x, diff_p, w, label="Diff (a-b mod p)")
    ax_pr.bar(x + w, carry_p, w, label="Carry Bit I(ka+kb≥p)")
    ax_pr.axhline(50.8, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax_pr.set_xticks(x)
    ax_pr.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    ax_pr.set_ylabel("Held-Out Probe Acc (%)", fontsize=9)
    ax_pr.set_ylim(0, 108)
    ax_pr.set_title("B. Latent Variable Probes on H1", fontsize=10, fontweight="bold")
    ax_pr.grid(True, axis="y", alpha=0.3)
    ax_pr.legend(fontsize=7.5, loc="upper right")

    # Panel 2C: Minimal Causal Sub-Circuit Size (L0 neurons for >=95% acc)
    ax_l0 = fig.add_subplot(sub[0, 2])
    h1_min = [pruning[nm]["h1"]["min_neurons_95acc"] for nm in names]
    h2_min = [pruning[nm]["h2"]["min_neurons_95acc"] for nm in names]
    ax_l0.bar(x - 0.18, h1_min, 0.36, label="H1 min neurons (≥95%)")
    ax_l0.bar(x + 0.18, h2_min, 0.36, label="H2 min neurons (≥95%)")
    for idx, (v1, v2) in enumerate(zip(h1_min, h2_min)):
        ax_l0.text(idx - 0.18, v1 + 3, str(v1), ha="center", va="bottom", fontsize=7.5)
        ax_l0.text(idx + 0.18, v2 + 3, str(v2), ha="center", va="bottom", fontsize=7.5)
    ax_l0.set_xticks(x)
    ax_l0.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    ax_l0.set_ylabel("# Neurons (out of 256)", fontsize=9)
    ax_l0.set_title("C. Minimal Causal Circuit Size (L0)", fontsize=10, fontweight="bold")
    ax_l0.grid(True, axis="y", alpha=0.3)
    ax_l0.legend(fontsize=7.5)

    fig.suptitle(f"Mechanistic Circuitry Audit on (a + b) mod {mod}", fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="#faf9f6")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", type=int, default=59)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    ckpt_dir = os.path.join(args.out_dir, f"checkpoints_mod{args.mod}")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device(args.device)
    data = [t.to(device) for t in make_dataset(args.mod)]
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data

    cfgs = audit_configs(args.mod)
    models, train_infos = {}, {}
    print(f"=== Training / Loading {len(cfgs)} Models on (a + b) mod {args.mod} ===")
    for cfg in cfgs:
        m, info = train_or_load(cfg, data, ckpt_dir, device, retrain=args.retrain)
        models[cfg.name] = m
        train_infos[cfg.name] = info

    names = [c.name for c in cfgs]
    audits, probes, pruning = {}, {}, {}

    print("\n=== Running Mechanistic Circuit Audit ===")
    for nm in names:
        audits[nm] = fourier_audit(models[nm], args.mod, a_te, b_te, y_te)
        probes[nm] = latent_variable_probes(models[nm], data, args.mod)
        pruning[nm] = sparsity_and_pruning_audit(models[nm], a_te, b_te, y_te)

    # Nonlinear MLP stitching vs sQ and Linear W against l2_gelu (both directions on H1 and H2)
    ref = "l2_gelu"
    stitching = {}
    print(f"\n=== Running sQ / Linear W / Nonlinear MLP Stitching vs {ref} ===")
    for nm in names:
        st_h1_sq_fwd = stitch_hidden(models[ref], models[nm], a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h1")["acc"]
        st_h1_w_fwd = stitch_hidden(models[ref], models[nm], a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h1")["acc"]
        st_h1_mlp_fwd = nonlinear_mlp_stitch(models[ref], models[nm], data, layer="h1")

        st_h1_sq_rev = stitch_hidden(models[nm], models[ref], a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h1")["acc"]
        st_h1_w_rev = stitch_hidden(models[nm], models[ref], a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h1")["acc"]
        st_h1_mlp_rev = nonlinear_mlp_stitch(models[nm], models[ref], data, layer="h1")

        st_h2_sq_rev = stitch_hidden(models[nm], models[ref], a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h2")["acc"]
        st_h2_w_rev = stitch_hidden(models[nm], models[ref], a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h2")["acc"]
        st_h2_mlp_rev = nonlinear_mlp_stitch(models[nm], models[ref], data, layer="h2")

        stitching[nm] = {
            "h1_fwd_sq": st_h1_sq_fwd, "h1_fwd_w": st_h1_w_fwd, "h1_fwd_mlp": st_h1_mlp_fwd,
            "h1_rev_sq": st_h1_sq_rev, "h1_rev_w": st_h1_w_rev, "h1_rev_mlp": st_h1_mlp_rev,
            "h2_rev_sq": st_h2_sq_rev, "h2_rev_w": st_h2_w_rev, "h2_rev_mlp": st_h2_mlp_rev,
        }

    # Print crisp summary tables
    print("\n=== Table 1: Fourier & Circuit Signature ===")
    hdr1 = (
        f"{'Model':15s} | {'Test':>5s} | {'E_top3F':>7s} | {'LineCorr':>8s} | {'Abl@K3':>6s} | {'Abl@K8':>6s} | "
        f"{'H1_top10F':>9s} | {'H1_diag':>7s} | {'H1_diff':>7s} | {'H1_sumR2':>8s}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    for nm in names:
        a = audits[nm]
        h1f = a["h1_fft"]
        print(
            f"{nm:15s} | {train_infos[nm]['test_acc']*100:4.1f}% | {a['emb_top3_freq_energy']*100:6.1f}% | "
            f"{a['emb_pc1_line_corr']:8.3f} | {a['ablation_curve']['3']*100:5.1f}% | {a['ablation_curve']['8']*100:5.1f}% | "
            f"{h1f['top10_2d_fft_frac']*100:8.1f}% | {h1f['diag_sum_frac']*100:6.1f}% | "
            f"{h1f['antidiag_diff_frac']*100:6.1f}% | {h1f['sum_invariance_r2']:8.3f}"
        )

    print("\n=== Table 2: Latent Probes, L0 Sparsity, & Nonlinear MLP Stitching (vs l2_gelu) ===")
    hdr2 = (
        f"{'Model':15s} | {'P_sum':>5s} | {'P_diff':>6s} | {'P_carry':>7s} | "
        f"{'H1_L0':>5s} | {'H2_L0':>5s} | {'H1->ref(sQ/W/MLP)':>19s} | {'H2->ref(sQ/W/MLP)':>19s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for nm in names:
        pr = probes[nm]
        sp = pruning[nm]
        st = stitching[nm]
        s_h1 = f"{st['h1_rev_sq']*100:4.0f}/{st['h1_rev_w']*100:3.0f}/{st['h1_rev_mlp']*100:3.0f}%"
        s_h2 = f"{st['h2_rev_sq']*100:4.0f}/{st['h2_rev_w']*100:3.0f}/{st['h2_rev_mlp']*100:3.0f}%"
        print(
            f"{nm:15s} | {pr['h1_probe_sum_acc']*100:4.1f}% | {pr['h1_probe_diff_acc']*100:5.1f}% | "
            f"{pr['h1_probe_carry_aut_max_acc']*100:6.1f}% | "
            f"{sp['h1']['min_neurons_95acc']:5d} | {sp['h2']['min_neurons_95acc']:5d} | "
            f"{s_h1:>19s} | {s_h2:>19s}"
        )

    # Strip large numpy arrays before saving JSON
    json_out = {"mod": args.mod, "models": {}}
    for nm in names:
        a_clean = {k: v for k, v in audits[nm].items() if not k.startswith("_")}
        json_out["models"][nm] = {
            "train": train_infos[nm],
            "fourier": a_clean,
            "probes": probes[nm],
            "pruning": pruning[nm],
            "stitching_vs_l2_gelu": stitching[nm],
        }
    json_path = os.path.join(args.out_dir, f"circuit_audit_mod{args.mod}.json")
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)

    plot_path = os.path.join(args.out_dir, f"circuit_audit_mod{args.mod}.png")
    plot_circuit_gallery(names, audits, probes, pruning, args.mod, plot_path)
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved Plot -> {plot_path}")


if __name__ == "__main__":
    main()
