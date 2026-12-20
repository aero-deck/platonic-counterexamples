"""Generate bespoke, publication-grade figures for the reworked Exotic Norms Field Guide.

Every metric section gets its own paired visual:
  Left  = exact mathematical geometry (unit ball, geodesics, potential landscape, or ultrametric tree)
  Right = real empirical representation & mechanism extracted from saved checkpoints on mod 59 / mod 64
"""

from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from exotic_norms import ExoticModArithModel
from circuit_audit import audit_configs
from models import ModArithModel

BG = "#faf9f6"
INK = "#1c1917"
MUTED = "#57534e"
GRID = "#e7e5e4"

C = {
    "l2": "#2563eb",
    "l1": "#dc2626",
    "linf": "#0d9488",
    "nuc": "#7c3aed",
    "aniso": "#d97706",
    "hyp": "#be123c",
    "mex": "#ea580c",
    "orb": "#0284c7",
    "torus": "#0f766e",
    "topk": "#4f46e5",
    "wind": "#b45309",
    "ast": "#9333ea",
    "padic": "#15803d",
    "eproto": "#0891b2",
    "inter": "#c026d3",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#d6d3d1",
    "axes.linewidth": 0.9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.7, zorder=0)


def _clean_3d(ax, lim=1.25):
    ax.set_facecolor(BG)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    for v in ([lim, 0, 0], [0, lim, 0], [0, 0, lim]):
        ax.plot([-v[0], v[0]], [-v[1], v[1]], [-v[2], v[2]], color="#a8a29e", lw=0.8, alpha=0.5, ls="--")
    ax.view_init(elev=22, azim=36)


# ---------------------------------------------------------------------------
# 0. Master Overview: All Generalizing Geometries Leaderboard + Rank Landscape
# ---------------------------------------------------------------------------

def make_exotic_overview(results_dir: str, out_path: str):
    with open(os.path.join(results_dir, "exotic_mod59.json")) as f:
        ex59 = json.load(f)
    with open(os.path.join(results_dir, "exotic_mod64.json")) as f:
        ex64 = json.load(f)
    with open(os.path.join(results_dir, "first_pass_mod59.json")) as f:
        fp = json.load(f)
    with open(os.path.join(results_dir, "interleaved_norms.json")) as f:
        inter = json.load(f)

    # Curated generalizing models sorted from strongest to weakest H1 sQ break
    entries = [
        ("Bounded Euclidean Proto (mod 59)", ex59["models"]["euclidean_proto"]["audit"]["h1_st_sq"], ex59["models"]["euclidean_proto"]["audit"]["h1_st_w"], ex59["models"]["euclidean_proto"]["audit"]["h1_st_mlp"], ex59["models"]["euclidean_proto"]["train"]["e_eff_rank"], ex59["models"]["euclidean_proto"]["train"]["h2_eff_rank"], C["eproto"]),
        ("Hyperbolic Poincaré (mod 59)", ex59["models"]["hyperbolic_poincare"]["audit"]["h1_st_sq"], ex59["models"]["hyperbolic_poincare"]["audit"]["h1_st_w"], 0.018, ex59["models"]["hyperbolic_poincare"]["train"]["e_eff_rank"], ex59["models"]["hyperbolic_poincare"]["train"]["h2_eff_rank"], C["hyp"]),
        ("Mexican-Hat Pairwise (mod 59)", ex59["models"]["mexican_hat_pair"]["audit"]["h1_st_sq"], ex59["models"]["mexican_hat_pair"]["audit"]["h1_st_w"], 0.010, ex59["models"]["mexican_hat_pair"]["train"]["e_eff_rank"], ex59["models"]["mexican_hat_pair"]["train"]["h2_eff_rank"], C["mex"]),
        ("2-Adic / 6-Bit Tower (mod 64)", ex64["models"]["bits6_mod64"]["audit"]["h1_st_sq"], ex64["models"]["bits6_mod64"]["audit"]["h1_st_w"], 0.314, ex64["models"]["bits6_mod64"]["train"]["e_eff_rank"], ex64["models"]["bits6_mod64"]["train"]["h2_eff_rank"], C["padic"]),
        ("L1 Cross-Polytope (mod 59)", 0.03, 0.04, 0.65, fp["models"]["l1_polytope"]["emb_geom"]["eff_rank"], fp["models"]["l1_polytope"]["hid_geom"]["eff_rank"], C["l1"]),
        ("Token-Interleaved Mex/L2 (mod 59)", inter["token_interleaved"]["stitch_vs_l2"]["h1_sq"] / 100.0, inter["token_interleaved"]["stitch_vs_l2"]["h1_w"] / 100.0, inter["token_interleaved"]["stitch_vs_l2"]["h1_mlp"] / 100.0, inter["token_interleaved"]["e_eff_rank"], inter["token_interleaved"]["h2_eff_rank"], C["inter"]),
        ("Randers Wind Norm (mod 59)", ex59["models"]["randers_wind"]["audit"]["h1_st_sq"], ex59["models"]["randers_wind"]["audit"]["h1_st_w"], 0.719, ex59["models"]["randers_wind"]["train"]["e_eff_rank"], ex59["models"]["randers_wind"]["train"]["h2_eff_rank"], C["wind"]),
        ("Orbital Shells sin²(πr)", ex59["models"]["orbital_shells"]["audit"]["h1_st_sq"], ex59["models"]["orbital_shells"]["audit"]["h1_st_w"], 0.997, ex59["models"]["orbital_shells"]["train"]["e_eff_rank"], ex59["models"]["orbital_shells"]["train"]["h2_eff_rank"], C["orb"]),
        ("Top-k Permutohedron", ex59["models"]["topk_permutohedron"]["audit"]["h1_st_sq"], ex59["models"]["topk_permutohedron"]["audit"]["h1_st_w"], None, ex59["models"]["topk_permutohedron"]["train"]["e_eff_rank"], ex59["models"]["topk_permutohedron"]["train"]["h2_eff_rank"], C["topk"]),
        ("Astroid Quasi-Norm (L₀.₅)", ex59["models"]["astroid_p05"]["audit"]["h1_st_sq"], ex59["models"]["astroid_p05"]["audit"]["h1_st_w"], 0.640, ex59["models"]["astroid_p05"]["train"]["e_eff_rank"], ex59["models"]["astroid_p05"]["train"]["h2_eff_rank"], C["ast"]),
        ("Flat-Torus Norm (L∞,₂)", ex59["models"]["torus_linf2"]["audit"]["h1_st_sq"], ex59["models"]["torus_linf2"]["audit"]["h1_st_w"], None, ex59["models"]["torus_linf2"]["train"]["e_eff_rank"], ex59["models"]["torus_linf2"]["train"]["h2_eff_rank"], C["torus"]),
        ("Nuclear S₁ (Rank-6 Torus)", 0.45, 0.55, 0.51, fp["models"]["nuclear_relu"]["emb_geom"]["eff_rank"], fp["models"]["nuclear_relu"]["hid_geom"]["eff_rank"], C["nuc"]),
        ("L2 Sphere (Reference)", 1.00, 1.00, 1.00, ex59["models"]["l2_baseline"]["train"]["e_eff_rank"], ex59["models"]["l2_baseline"]["train"]["h2_eff_rank"], C["l2"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.6), facecolor=BG, gridspec_kw={"width_ratios": [1.30, 1.0]})

    # Left: H1 Stitching Leaderboard (sQ, Linear W, Nonlinear MLP)
    y = np.arange(len(entries))[::-1]
    h = 0.26
    for idx, (label, sq, wv, mlp, er, hr, col) in enumerate(entries):
        yi = y[idx]
        ax1.barh(yi + h, sq * 100, height=h, color=col, alpha=0.95, label="sQ (Scaling+Rot)" if idx == 0 else None)
        ax1.barh(yi, wv * 100, height=h, color=col, alpha=0.42, edgecolor=col, lw=0.8, label="Linear W" if idx == 0 else None)
        if mlp is not None:
            ax1.barh(yi - h, mlp * 100, height=h, color="#1c1917", alpha=0.22, edgecolor="#1c1917", lw=0.8, hatch="///", label="Nonlinear MLP" if idx == 0 else None)
        ax1.text(sq * 100 + 1.2, yi + h, f"{sq*100:.0f}%", va="center", fontsize=7.6, fontweight="bold", color=col)

    ax1.axvline(100 / 59, color="#78716c", ls="--", lw=1.0, alpha=0.7)
    ax1.set_yticks(y)
    ax1.set_yticklabels([e[0] for e in entries], fontsize=8.8)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("H1 → L2 Reference Stitched Test Accuracy (%)", fontsize=9.5)
    ax1.set_title("A. Full Exotic Norm Leaderboard (Layer-1 Stitching vs. L2)", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax1)
    # Custom legend with neutral swatches
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#57534e", alpha=0.95, label="Scaling + Rotation (sQ)"),
        Patch(facecolor="#57534e", alpha=0.38, edgecolor="#57534e", label="Unrestricted Linear (W)"),
        Patch(facecolor="#1c1917", alpha=0.20, edgecolor="#1c1917", hatch="///", label="Nonlinear 2-Layer MLP"),
    ]
    ax1.legend(handles=handles, loc="upper right", fontsize=8, frameon=True, facecolor=BG, edgecolor=GRID)

    # Right: Effective Rank Landscape (E eff_rank vs H2 eff_rank)
    offsets = {
        "Bounded Euclidean Proto (mod 59)": (8, -2),
        "Hyperbolic Poincaré (mod 59)": (8, -6),
        "Mexican-Hat Pairwise (mod 59)": (-96, -18),
        "2-Adic / 6-Bit Tower (mod 64)": (-124, 6),
        "L1 Cross-Polytope (mod 59)": (8, -6),
        "Token-Interleaved Mex/L2 (mod 59)": (-118, -10),
        "Randers Wind Norm (mod 59)": (-110, -14),
        "Orbital Shells sin²(πr)": (-115, -4),
        "Top-k Permutohedron": (-118, 8),
        "Astroid Quasi-Norm (L₀.₅)": (8, -4),
        "Flat-Torus Norm (L∞,₂)": (-124, -14),
        "Nuclear S₁ (Rank-6 Torus)": (8, 5),
        "L2 Sphere (Reference)": (-32, -18),
    }
    for label, sq, wv, mlp, er, hr, col in entries:
        ax2.scatter(er, hr, s=115, color=col, edgecolors="white", lw=1.4, zorder=4)
        short = label.split(" (")[0]
        dx, dy = offsets[label]
        ax2.annotate(short, (er, hr), xytext=(dx, dy), textcoords="offset points", fontsize=8.1, fontweight="bold", color=col)

    ax2.set_yscale("log")
    ax2.set_xlim(2, 33)
    ax2.set_ylim(3.2, 200)
    ax2.set_xlabel("Embedding Effective Rank (out of 32)", fontsize=9.5)
    ax2.set_ylabel("Hidden Layer H2 Effective Rank (log scale)", fontsize=9.5)
    ax2.set_title("B. Dimensionality Span Across Norms (30× Range)", fontsize=11, fontweight="bold", pad=10)
    _clean_ax(ax2)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)



# ---------------------------------------------------------------------------
# 1. Hyperbolic Poincaré Ball: Geodesics + Real 4D Clifford Torus
# ---------------------------------------------------------------------------

def make_sec_hyperbolic(results_dir: str, out_path: str):
    fig = plt.figure(figsize=(13.8, 4.8), facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 0.95], wspace=0.28)

    # Panel A: Poincaré Disk with Geodesics & Hyperbolic Circles
    ax1 = fig.add_subplot(gs[0, 0])
    th = np.linspace(0, 2 * np.pi, 400)
    ax1.fill(np.cos(th), np.sin(th), color=C["hyp"], alpha=0.06)
    ax1.plot(np.cos(th), np.sin(th), color=C["hyp"], lw=2.2)

    # Orthogonal geodesic arcs (circles perpendicular to unit circle)
    for ang in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        # Center at distance D > 1, radius sqrt(D^2 - 1)
        for D in [1.35, 2.0]:
            rad = math.sqrt(D * D - 1.0)
            cx, cy = D * math.cos(ang), D * math.sin(ang)
            t = np.linspace(0, 2 * np.pi, 500)
            gx, gy = cx + rad * np.cos(t), cy + rad * np.sin(t)
            inside = gx * gx + gy * gy <= 0.998
            ax1.plot(gx[inside], gy[inside], color=C["hyp"], alpha=0.28, lw=1.0)

    # Concentric hyperbolic distance contours (Euclidean r = tanh(d/2))
    for d_h in [0.85, 1.6, 2.5]:
        r_e = math.tanh(d_h / 2.0)
        ls = "-" if abs(d_h - 0.85) < 0.1 else "--"
        lw = 1.8 if abs(d_h - 0.85) < 0.1 else 0.9
        ax1.plot(r_e * np.cos(th), r_e * np.sin(th), color=INK if ls == "-" else MUTED, ls=ls, lw=lw, alpha=0.7)
    ax1.text(0, 0.44, "Learned radius\nr = 0.40", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=INK)
    ax1.text(0, -1.16, "Boundary ‖x‖ → 1 (d_H → ∞)", ha="center", fontsize=8.5, color=C["hyp"], fontweight="bold")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.22, 1.22)
    ax1.set_ylim(-1.25, 1.18)
    ax1.axis("off")
    ax1.set_title("Poincaré Ball Geometry (𝔹ᵈ)", fontsize=10.8, fontweight="bold", color=C["hyp"], pad=6)

    # Load actual hyperbolic checkpoint
    m = ExoticModArithModel("hyperbolic_poincare", mod=59)
    m.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "hyperbolic_poincare.pt"), map_location="cpu", weights_only=True))
    m.eval()
    a_g = torch.arange(59).repeat_interleave(59)
    b_g = torch.arange(59).repeat(59)
    with torch.no_grad():
        H2 = m.encode(a_g, b_g).numpy()
        U = m._to_poincare(m.prototypes).numpy()
    y_g = (a_g.numpy() + b_g.numpy()) % 59
    # Class means in H2
    means = np.array([H2[y_g == r].mean(axis=0) for r in range(59)])
    Mc = means - means.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    proj = Mc @ Vt[:3].T  # 3D projection of the 4D Clifford torus!

    # Panel B: 3D view of learned 59 class centroids on the 4D Clifford Torus
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    ax2.set_facecolor(BG)
    ax2.set_axis_off()
    # Order by frequency k=11 so the circle loop is crisp
    colors = plt.cm.hsv(np.linspace(0, 1, 59, endpoint=False))
    order11 = np.argsort((11 * np.arange(59)) % 59)
    p_ord = proj[order11]
    ax2.plot(p_ord[:, 0], p_ord[:, 1], p_ord[:, 2], color=C["hyp"], alpha=0.35, lw=1.2)
    ax2.scatter(proj[:, 0], proj[:, 1], proj[:, 2], c=colors, s=42, edgecolors="white", lw=0.4, depthshade=False)
    ax2.view_init(elev=24, azim=35)
    ax2.set_title("Learned H2 Class Centroids (3D PCA of 4D Torus)", fontsize=10.3, fontweight="bold", pad=4)

    # Panel C: Razor-sharp 4D Variance Spectrum of H2
    ax3 = fig.add_subplot(gs[0, 2])
    var_pct = (S ** 2) / (S ** 2).sum() * 100
    bars = ax3.bar(np.arange(1, 9), var_pct[:8], color=[C["hyp"]] * 4 + ["#d6d3d1"] * 4, edgecolor="white")
    for i in range(4):
        ax3.text(i + 1, var_pct[i] + 1.5, f"{var_pct[i]:.1f}%", ha="center", fontsize=8, fontweight="bold", color=C["hyp"])
    ax3.annotate("99.8% in 4 dims\n(2 circles: k=11, 23)", xy=(4.4, 15), xytext=(4.6, 33),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.1), fontsize=8.3, fontweight="bold")
    ax3.set_xticks(range(1, 9))
    ax3.set_xlabel("Principal Component Index", fontsize=9)
    ax3.set_ylabel("H2 Variance Explained (%)", fontsize=9)
    ax3.set_ylim(0, 56)
    ax3.set_title("Exact Rank-4 Collapse (100% Acc)", fontsize=10.5, fontweight="bold", pad=6)
    _clean_ax(ax3)

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)



# ---------------------------------------------------------------------------
# 2. Mexican-Hat Pairwise Potential: Landscape + Pair Dist + H1 Axes Collapse
# ---------------------------------------------------------------------------

def make_sec_mexican_hat(results_dir: str, out_path: str):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.4), facecolor=BG)

    # Panel A: 2D Mexican-Hat / Zero-at-1 Potential Landscape
    grid = np.linspace(-2.1, 2.1, 260)
    X, Y = np.meshgrid(grid, grid)
    R = np.hypot(X, Y)
    V = (R - 1.0) ** 2
    cf = ax1.contourf(X, Y, np.clip(V, 0, 1.3), levels=18, cmap="Oranges")
    th = np.linspace(0, 2 * np.pi, 300)
    ax1.plot(np.cos(th), np.sin(th), color="#1c1917", lw=2.2, ls="--", label="Zero-cost ring (r = 1)")
    ax1.scatter([0], [0], color="#dc2626", s=50, zorder=5)
    ax1.text(0, 0.14, "Repulsion\n(r → 0)", ha="center", fontsize=8, fontweight="bold", color="#7f1d1d")
    ax1.set_aspect("equal")
    ax1.set_xlabel("Δx₁", fontsize=9)
    ax1.set_ylabel("Δx₂", fontsize=9)
    ax1.set_title("Pairwise Ring-Zero Potential  (‖eᵢ−eⱼ‖ − 1)²", fontsize=10.2, fontweight="bold", color=C["mex"], pad=8)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor=BG)

    # Load checkpoint
    m = ExoticModArithModel("mexican_hat_pair", mod=59)
    m.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "mexican_hat_pair.pt"), map_location="cpu", weights_only=True))
    m.eval()
    ref = ExoticModArithModel("l2_baseline", mod=59)
    ref.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "l2_baseline.pt"), map_location="cpu", weights_only=True))
    ref.eval()

    with torch.no_grad():
        E = m.embed_tokens().numpy()
        E_ref = ref.embed_tokens().numpy()
        pd = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
        pd_ref = np.linalg.norm(E_ref[:, None, :] - E_ref[None, :, :], axis=-1)
        off = ~np.eye(59, dtype=bool)
        d_mex = pd[off]
        d_ref = pd_ref[off] / pd_ref[off].mean()  # normalized to mean 1 for shape comparison

    # Panel B: Empirical Pairwise Distance Distribution vs L2
    ax2.hist(d_mex, bins=32, density=True, color=C["mex"], alpha=0.78, label=f"Mexican-Hat (1.01 ± 0.10)")
    ax2.hist(d_ref, bins=32, density=True, color=C["l2"], alpha=0.35, edgecolor=C["l2"], lw=1.0, label="L2 Sphere (normalized mean=1)")
    ax2.axvline(1.0, color=INK, ls="--", lw=1.4)
    ax2.set_xlabel("Pairwise Distance ‖e(a) − e(b)‖₂", fontsize=9)
    ax2.set_ylabel("Density", fontsize=9)
    ax2.set_title("Learned Token Packing (All 1,711 Pairs ≈ 1.0)", fontsize=10.2, fontweight="bold", pad=8)
    _clean_ax(ax2)
    ax2.legend(fontsize=8, frameon=True, facecolor=BG)

    # Panel C: Deferred-Depth Circuit Shift (H1 2D-FFT energy decomposition)
    cats = ["Univariate Axes\n(a or b alone)", "Sum Diag\n(a + b)", "Diff Anti-Diag\n(a − b)", "H1 → L2\nMLP Stitch"]
    l2_vals = [73.5, 13.0, 13.0, 100.0]
    mex_vals = [98.6, 0.7, 0.7, 1.0]
    x = np.arange(len(cats))
    w = 0.34
    ax3.bar(x - w / 2, l2_vals, w, color=C["l2"], alpha=0.85, label="L2 Baseline")
    ax3.bar(x + w / 2, mex_vals, w, color=C["mex"], alpha=0.90, label="Mexican-Hat Pairwise")
    for xi, (v1, v2) in enumerate(zip(l2_vals, mex_vals)):
        ax3.text(xi - w / 2, v1 + 2, f"{v1:.0f}%", ha="center", fontsize=7.5, color=C["l2"], fontweight="bold")
        ax3.text(xi + w / 2, v2 + 2, f"{v2:.1f}%" if v2 < 10 else f"{v2:.0f}%", ha="center", fontsize=7.5, color=C["mex"], fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Percentage (%)", fontsize=9)
    ax3.set_title("H1 Rewiring: Addition Deferred to Layer 2", fontsize=10.2, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=8, loc="upper center", frameon=True, facecolor=BG)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Concentric Orbital Shells: sin^2(pi r) Ripple + Empirical Quantized Radii
# ---------------------------------------------------------------------------

def make_sec_orbital_shells(results_dir: str, out_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), facecolor=BG, gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left: 2D Concentric Ripple Potential sin^2(pi * r)
    g = np.linspace(-4.3, 4.3, 300)
    X, Y = np.meshgrid(g, g)
    R = np.hypot(X, Y)
    V = np.sin(np.pi * R) ** 2
    ax1.contourf(X, Y, V, levels=16, cmap="Blues")
    th = np.linspace(0, 2 * np.pi, 300)
    for r_int in [1, 2, 3, 4]:
        col = C["orb"] if r_int in (3, 4) else "#94a3b8"
        lw = 1.9 if r_int in (3, 4) else 0.9
        ax1.plot(r_int * np.cos(th), r_int * np.sin(th), color=col, lw=lw, ls="--")
        ax1.text(r_int * 0.72, r_int * 0.72, f"r={r_int}", fontsize=8, fontweight="bold", color=INK,
                 bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.8))
    ax1.set_aspect("equal")
    ax1.set_xlabel("x₁", fontsize=9)
    ax1.set_ylabel("x₂", fontsize=9)
    ax1.set_title("Concentric Orbital Potential  V(x) = sin²(π‖x‖₂)", fontsize=10.6, fontweight="bold", color=C["orb"], pad=8)

    # Right: Actual learned token radii from orbital_shells.pt
    m = ExoticModArithModel("orbital_shells", mod=59)
    m.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "orbital_shells.pt"), map_location="cpu", weights_only=True))
    m.eval()
    with torch.no_grad():
        E = m.embed_tokens().numpy()
        radii = np.linalg.norm(E, axis=-1)

    r_lin = np.linspace(0.5, 4.6, 400)
    ax2.plot(r_lin, np.sin(np.pi * r_lin) ** 2 * 35, color="#94a3b8", ls="--", lw=1.3, label="Potential well sin²(πr) (scaled)")
    ax2.hist(radii, bins=np.linspace(0.5, 4.6, 85), color=C["orb"], alpha=0.88, edgecolor="white", label="Learned ‖e(a)‖₂ (all 59 tokens)")
    ax2.annotate("Shell r = 3\n(38 tokens)", xy=(3.0, 32), xytext=(1.65, 30),
                 arrowprops=dict(arrowstyle="->", color=C["orb"], lw=1.3), fontsize=8.8, fontweight="bold", color=C["orb"])
    ax2.annotate("Shell r = 4\n(21 tokens)", xy=(4.0, 21), xytext=(3.15, 24),
                 arrowprops=dict(arrowstyle="->", color=C["orb"], lw=1.3), fontsize=8.8, fontweight="bold", color=C["orb"])
    ax2.set_xlabel("Token Embedding Radius ‖e(a)‖₂", fontsize=9.5)
    ax2.set_ylabel("Number of Tokens", fontsize=9.5)
    ax2.set_title("100% of Tokens Quantized onto Discrete Integer Shells (100% Acc)", fontsize=10.4, fontweight="bold", pad=8)
    _clean_ax(ax2)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor=BG)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Strictly Valid Exotic Convex Norms: L_{inf,2} Flat-Torus & Top-k Permutohedron
# ---------------------------------------------------------------------------

def make_sec_torus_topk(results_dir: str, out_path: str):
    fig = plt.figure(figsize=(14.4, 4.6), facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.18)

    # Panel A: 3D Cylinder = Unit Ball of max(sqrt(x^2+y^2), |z|) <= 1 (3D analogue of L_{inf,2} polydisk)
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    _clean_3d(ax1, lim=1.28)
    th = np.linspace(0, 2 * np.pi, 60)
    zs = np.linspace(-0.88, 0.88, 12)
    TH, ZZ = np.meshgrid(th, zs)
    r_c = 0.88
    ax1.plot_surface(r_c * np.cos(TH), r_c * np.sin(TH), ZZ, color=C["torus"], alpha=0.22, edgecolor="none")
    # Highlight top and bottom circular rims (the Shilov/torus boundary!)
    for z_rim in [-r_c, r_c]:
        ax1.plot(r_c * np.cos(th), r_c * np.sin(th), np.full_like(th, z_rim), color=C["torus"], lw=2.5)
        # Disk cap
        rr = np.linspace(0, r_c, 8)
        RR, T2 = np.meshgrid(rr, th)
        ax1.plot_surface(RR * np.cos(T2), RR * np.sin(T2), np.full_like(RR, z_rim), color=C["torus"], alpha=0.14, edgecolor="none")
    ax1.text2D(0.5, 0.98, r"$L_{\infty, 2}$ Polydisk / Flat-Torus Norm", transform=ax1.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color=C["torus"])
    ax1.text2D(0.5, 0.89, "Sharp rims = flat torus (S¹)ᵏ", transform=ax1.transAxes, ha="center", va="top", fontsize=8.5, color=MUTED)

    # Panel B: 3D Top-2 Norm Unit Ball = Rhombic Dodecahedron / Truncated Octahedron (|x|_(1) + |x|_(2) <= 1)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _clean_3d(ax2, lim=1.25)
    # Exact vertices of {x in R^3 : |x|_(1) + |x|_(2) <= 1} are:
    # 6 axial vertices (+-1, 0, 0) AND 8 cube vertices (+-0.5, +-0.5, +-0.5)! (Rhombic dodecahedron!)
    # Draw its 12 rhombic faces!
    faces_rd = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            faces_rd.append([[sx, 0, 0], [0.5*sx, 0.5*sy, 0.5], [0, sy, 0], [0.5*sx, 0.5*sy, -0.5]])
    for sx in (-1, 1):
        for sz in (-1, 1):
            faces_rd.append([[sx, 0, 0], [0.5*sx, 0.5, 0.5*sz], [0, 0, sz], [0.5*sx, -0.5, 0.5*sz]])
    for sy in (-1, 1):
        for sz in (-1, 1):
            faces_rd.append([[0, sy, 0], [0.5, 0.5*sy, 0.5*sz], [0, 0, sz], [-0.5, 0.5*sy, 0.5*sz]])
    poly = Poly3DCollection(faces_rd, facecolors=C["topk"], alpha=0.22, edgecolors=C["topk"], linewidths=1.2)
    ax2.add_collection3d(poly)
    ax2.text2D(0.5, 0.98, r"Top-$k$ Vector Norm  $\|x\|_{(k)}$", transform=ax2.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color=C["topk"])
    ax2.text2D(0.5, 0.89, "Rhombic dodecahedron (k=2 in 3D)", transform=ax2.transAxes, ha="center", va="top", fontsize=8.5, color=MUTED)

    # Panel C: Empirical comparison of H2 Rank & H1/H2 Stitching vs L2
    ax3 = fig.add_subplot(gs[0, 2])
    with open(os.path.join(results_dir, "exotic_mod59.json")) as f:
        ex59 = json.load(f)
    models = ["l2_baseline", "torus_linf2", "topk_permutohedron"]
    labels = ["L2 Sphere", "Torus L∞,₂", "Top-k Norm"]
    cols = [C["l2"], C["torus"], C["topk"]]
    x = np.arange(3)
    w = 0.25
    h2_r = [ex59["models"][k]["train"]["h2_eff_rank"] for k in models]
    h1_sq = [ex59["models"][k]["audit"]["h1_st_sq"] * 100 for k in models]
    h2_sq = [ex59["models"][k]["audit"]["h2_st_sq"] * 100 for k in models]

    ax3.bar(x - w, h2_r, w, color=cols, alpha=0.9, label="H2 Effective Rank")
    ax3.bar(x, h1_sq, w, color=cols, alpha=0.45, edgecolor=cols, lw=1.0, label="H1 sQ Stitch (%)")
    ax3.bar(x + w, h2_sq, w, color="#1c1917", alpha=0.22, edgecolor="#1c1917", lw=0.9, hatch="///", label="H2 sQ Stitch (%)")
    for i in range(3):
        ax3.text(i - w, h2_r[i] + 3, f"{h2_r[i]:.0f}", ha="center", fontsize=7.6, fontweight="bold", color=cols[i])
        ax3.text(i, h1_sq[i] + 3, f"{h1_sq[i]:.0f}%", ha="center", fontsize=7.2, color=cols[i])
        ax3.text(i + w + 0.03, h2_sq[i] + 3, f"{h2_sq[i]:.0f}%", ha="center", fontsize=7.2, color=INK)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.8)
    ax3.set_ylim(0, 155)
    ax3.set_title("Empirical Behavior: High-Rank H2, Broken H1", fontsize=10.3, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor=BG)

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)



# ---------------------------------------------------------------------------
# 5. Asymmetric Randers Wind Norm & Non-Convex Astroid L_0.5 Quasi-Norm
# ---------------------------------------------------------------------------

def make_sec_randers_astroid(results_dir: str, out_path: str):
    fig = plt.figure(figsize=(14.4, 4.6), facecolor=BG)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.24)

    # Panel A: 2D Asymmetric Randers Wind Unit Ball ||x||_2 + 0.65 * v^T x = 1
    ax1 = fig.add_subplot(gs[0, 0])
    th = np.linspace(0, 2 * np.pi, 400)
    # In polar coords: r * (1 + v * cos(th)) = 1 -> r = 1 / (1 + 0.65 cos(th)) -> ellipse shifted upwind!
    # Wait: wind blowing RIGHT (+x) makes moving RIGHT cheaper -> ||x||_2 - 0.65 x_1 <= 1! Let's plot ||x||_2 + 0.65 x_1 = 1 (cheap left, expensive right)
    w_s = 0.62
    r_w = 1.0 / (1.0 + w_s * np.cos(th))
    # Normalize for neat visual scale
    scale = 0.55
    ax1.plot(scale * np.cos(th), scale * np.sin(th), color="#94a3b8", ls="--", lw=1.1, label="Symmetric L2")
    ax1.fill(scale * r_w * np.cos(th), scale * r_w * np.sin(th), color=C["wind"], alpha=0.20)
    ax1.plot(scale * r_w * np.cos(th), scale * r_w * np.sin(th), color=C["wind"], lw=2.4, label="Randers ‖x‖₂ + vᵀx = 1")
    ax1.scatter([0], [0], color=INK, s=35, zorder=5)
    ax1.annotate("", xy=(0.75, 0), xytext=(0.05, 0), arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.2))
    ax1.text(0.45, 0.14, "Penalty wind v\n(upwind = costly)", fontsize=7.8, fontweight="bold", color="#dc2626", ha="center")
    ax1.text(-1.1, -0.15, "Downwind\n(cheap!)", fontsize=8, fontweight="bold", color=C["wind"], ha="center")
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.65, 1.05)
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_xlabel("x₁ (wind axis)", fontsize=9)
    ax1.set_ylabel("x₂", fontsize=9)
    ax1.set_title("Asymmetric Randers Wind Unit Ball", fontsize=10.3, fontweight="bold", color=C["wind"], pad=8)
    _clean_ax(ax1)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor=BG)

    # Panel B: 3D Non-Convex Astroid Star (|x|^0.5 + |y|^0.5 + |z|^0.5 = 1)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    _clean_3d(ax2, lim=1.18)
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 32)
    U, V = np.meshgrid(u, v)
    sx, sy, sz = np.cos(U) * np.sin(V), np.sin(U) * np.sin(V), np.cos(V)
    # Map unit sphere points onto L_0.5 surface: x -> sign(x) |x|^4 (since (|x|^4)^0.5 = x^2 and sum x^2 = 1!)
    ax_s = np.sign(sx) * (np.abs(sx) ** 4)
    ay_s = np.sign(sy) * (np.abs(sy) ** 4)
    az_s = np.sign(sz) * (np.abs(sz) ** 4)
    ax2.plot_surface(ax_s, ay_s, az_s, color=C["ast"], alpha=0.28, edgecolor="none")
    ax2.plot_wireframe(ax_s, ay_s, az_s, rstride=5, cstride=5, color=C["ast"], alpha=0.55, lw=0.7)
    ax2.text2D(0.5, 0.98, r"Non-Convex $L_{0.5}$ Astroid Star", transform=ax2.transAxes, ha="center", va="top", fontsize=10.5, fontweight="bold", color=C["ast"])
    ax2.text2D(0.5, 0.89, "Caves inward → razor-thin axial spikes", transform=ax2.transAxes, ha="center", va="top", fontsize=8.5, color=MUTED)

    # Panel C: Empirical Wind Projection & Astroid Sparsity / Stitching
    ax3 = fig.add_subplot(gs[0, 2])
    m_w = ExoticModArithModel("randers_wind", mod=59)
    m_w.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "randers_wind.pt"), map_location="cpu", weights_only=True))
    m_w.eval()
    with torch.no_grad():
        Ew = m_w.embed_tokens().numpy()
        v_dir = m_w.emb_norm.v.numpy()
        v_unit = v_dir / np.linalg.norm(v_dir)
        proj_wind = Ew @ v_unit
        # Compare against perpendicular direction
        perp = np.zeros_like(v_unit); perp[0] = 1.0
        perp = perp - (perp @ v_unit) * v_unit
        perp /= np.linalg.norm(perp)
        proj_perp = Ew @ perp

    ax3.hist(proj_wind, bins=18, color=C["wind"], alpha=0.80, label=f"Along wind v (mean={proj_wind.mean():+.2f})")
    ax3.hist(proj_perp, bins=18, color=C["l2"], alpha=0.35, edgecolor=C["l2"], label=f"Perpendicular (mean={proj_perp.mean():+.2f})")
    ax3.axvline(0, color=INK, ls="--", lw=1.1)
    ax3.set_xlabel("Token Embedding Projection", fontsize=9)
    ax3.set_ylabel("Token Count", fontsize=9)
    ax3.set_title("Randers Drift: Embeddings Shift Downwind (100% Acc)", fontsize=10.1, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=7.8, frameon=True, facecolor=BG)

    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)



# ---------------------------------------------------------------------------
# 6. Spectral Nuclear Norm (S1) & Clock vs Pizza Split
# ---------------------------------------------------------------------------

def make_sec_nuclear_clock(results_dir: str, out_path: str):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.4), facecolor=BG)

    cfgs = {c.name: c for c in audit_configs(59)}
    m_l2 = ModArithModel(cfgs["l2_gelu"])
    m_l2.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_mod59", "l2_gelu.pt"), map_location="cpu", weights_only=True))
    m_nuc = ModArithModel(cfgs["nuclear_relu"])
    m_nuc.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_mod59", "nuclear_relu.pt"), map_location="cpu", weights_only=True))
    m_clk = ModArithModel(cfgs["bilinear_clock"])
    m_clk.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_mod59", "bilinear_clock.pt"), map_location="cpu", weights_only=True))

    with torch.no_grad():
        E_l2 = m_l2.embed_tokens().numpy()
        E_nuc = m_nuc.embed_tokens().numpy()
        sv_l2 = np.linalg.svd(E_l2 - E_l2.mean(0), compute_uv=False)
        sv_nuc = np.linalg.svd(E_nuc - E_nuc.mean(0), compute_uv=False)

        a_g = torch.arange(59).repeat_interleave(59)
        b_g = torch.arange(59).repeat(59)
        H1_clk = m_clk.encode_h1(a_g, b_g).numpy().reshape(59, 59, -1)
        H1_nuc = m_nuc.encode_h1(a_g, b_g).numpy().reshape(59, 59, -1)

    # Panel A: Real Singular Value Cliff (Frobenius S2 vs Nuclear S1)
    ax1.plot(np.arange(1, 33), sv_l2 / sv_l2[0], marker="o", ms=3.5, lw=2.0, color=C["l2"], label="Frobenius S₂ (L2): smooth tail")
    ax1.plot(np.arange(1, 33), sv_nuc / sv_nuc[0], marker="o", ms=3.5, lw=2.2, color=C["nuc"], label="Nuclear S₁: exact rank-6 cliff")
    ax1.axvline(6.5, color=C["nuc"], ls="--", lw=1.1, alpha=0.7)
    ax1.text(7.3, 0.15, "1000× drop\nafter 3 circles", fontsize=8.3, fontweight="bold", color=C["nuc"])
    ax1.set_yscale("log")
    ax1.set_ylim(2e-4, 1.8)
    ax1.set_xlabel("Singular Value Index", fontsize=9)
    ax1.set_ylabel("Normalized σᵢ / σ₁ (log)", fontsize=9)
    ax1.set_title("Empirical Singular Value Cliff (mod 59)", fontsize=10.3, fontweight="bold", pad=8)
    _clean_ax(ax1)
    ax1.legend(fontsize=8, loc="lower left", frameon=True, facecolor=BG)

    # Panel B: 2D FFT of Bilinear Clock (78% sum diagonal)
    def fft_img(H):
        Hc = H - H.mean((0, 1), keepdims=True)
        pw = np.sum(np.abs(np.fft.fft2(Hc, axes=(0, 1))) ** 2, axis=2)
        pw[0, 0] = 0
        return np.log10(np.fft.fftshift(pw) + 1e-6)

    ax2.imshow(fft_img(H1_clk), cmap="magma", origin="lower", aspect="equal")
    ax2.set_title("Bilinear Clock · H1 2D FFT\n78% on sum diagonal (ω_a = ω_b)", fontsize=10, fontweight="bold", color="#0284c7", pad=6)
    ax2.set_xticks([]); ax2.set_yticks([])

    # Panel C: 2D FFT of Nuclear S1 Pizza (X-cross)
    ax3.imshow(fft_img(H1_nuc), cmap="magma", origin="lower", aspect="equal")
    ax3.set_title("Nuclear S₁ Pizza · H1 2D FFT\nX-cross interference (P_diff = 99.8%)", fontsize=10, fontweight="bold", color=C["nuc"], pad=6)
    ax3.set_xticks([]); ax3.set_yticks([])

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. 2-Adic Ultrametric Tree & Spontaneous {1,2,4,8,16,32} Carry Tower (mod 64)
# ---------------------------------------------------------------------------

def make_sec_padic_mod64(results_dir: str, out_path: str):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})

    # Panel A: 2-Adic Ultrametric Binary Tree (3 levels = mod 8 illustrated cleanly)
    ax1.set_xlim(-0.5, 7.5)
    ax1.set_ylim(-0.4, 3.6)
    ax1.axis("off")
    # Draw binary tree nodes
    levels = {
        3: [(3.5, "Z₆₄\n(all)")],
        2: [(1.5, "even\n(bit0=0)"), (5.5, "odd\n(bit0=1)")],
        1: [(0.5, "0 mod 4"), (2.5, "2 mod 4"), (4.5, "1 mod 4"), (6.5, "3 mod 4")],
        0: [(0, "0,8.."), (1, "4,12.."), (2, "2,10.."), (3, "6,14.."), (4, "1,9.."), (5, "5,13.."), (6, "3,11.."), (7, "7,15..")],
    }
    edges = [
        ((3.5, 3), (1.5, 2)), ((3.5, 3), (5.5, 2)),
        ((1.5, 2), (0.5, 1)), ((1.5, 2), (2.5, 1)),
        ((5.5, 2), (4.5, 1)), ((5.5, 2), (6.5, 1)),
        ((0.5, 1), (0, 0)), ((0.5, 1), (1, 0)),
        ((2.5, 1), (2, 0)), ((2.5, 1), (3, 0)),
        ((4.5, 1), (4, 0)), ((4.5, 1), (5, 0)),
        ((6.5, 1), (6, 0)), ((6.5, 1), (7, 0)),
    ]
    for (x0, y0), (x1, y1) in edges:
        ax1.plot([x0, x1], [y0, y1], color=C["padic"], lw=1.6, alpha=0.65)
    for y_lv, nodes in levels.items():
        for x_nd, txt in nodes:
            ax1.scatter([x_nd], [y_lv], s=55 if y_lv > 0 else 36, color=C["padic"], zorder=4)
            dy = 0.20 if y_lv > 0 else -0.22
            fs = 7.6 if y_lv > 0 else 6.6
            ax1.text(x_nd, y_lv + dy, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if y_lv >= 2 else "normal", color=INK)
    ax1.set_title("2-Adic Ultrametric Tree\n(shared LSBs = close; d₂(0,32)=1/32)", fontsize=10.0, fontweight="bold", color=C["padic"], pad=6)

    # Load mod 64 checkpoints
    m_l2 = ExoticModArithModel("l2_mod64", mod=64)
    m_l2.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod64", "l2_mod64.pt"), map_location="cpu", weights_only=True))
    m_b6 = ExoticModArithModel("bits6_mod64", mod=64)
    m_b6.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod64", "bits6_mod64.pt"), map_location="cpu", weights_only=True))
    with torch.no_grad():
        def freq_pct(model):
            E = model.embed_tokens().numpy()
            Ef = np.fft.rfft(E - E.mean(0), axis=0)
            pw = np.sum(np.abs(Ef) ** 2, axis=1)
            pw[0] = 0
            return pw / pw.sum() * 100
        f_l2 = freq_pct(m_l2)
        f_b6 = freq_pct(m_b6)

    # Panel B: Embedding Frequency Spectrum (exact powers of 2!)
    ks = np.arange(1, 33)
    ax2.bar(ks - 0.18, f_l2[1:], width=0.36, color=C["l2"], alpha=0.45, label="L2 Mod-64 (random freqs)")
    ax2.bar(ks + 0.18, f_b6[1:], width=0.36, color=C["padic"], alpha=0.92, label="6-Bit Tower (95% on 2^m!)")
    for p2 in [1, 2, 4, 8, 16, 32]:
        ax2.text(p2 + 0.18, f_b6[p2] + 0.8, str(p2), ha="center", fontsize=7.5, fontweight="bold", color=C["padic"])
    ax2.set_xlabel("Fourier Frequency k (mod 64)", fontsize=9)
    ax2.set_ylabel("Embedding Energy (%)", fontsize=9)
    ax2.set_ylim(0, 30)
    ax2.set_title("Spontaneous Dyadic Frequencies {1,2,4,8,16,32}", fontsize=10.0, fontweight="bold", pad=8)
    _clean_ax(ax2)
    ax2.legend(fontsize=7.8, loc="upper center", frameon=True, facecolor=BG)

    # Panel C: Per-Bit Carry Probes in H1
    with open(os.path.join(results_dir, "exotic_mod64.json")) as f:
        ex64 = json.load(f)
    c_l2 = ex64["models"]["l2_mod64"]["audit"]["carry_bit_accs"]
    c_b6 = ex64["models"]["bits6_mod64"]["audit"]["carry_bit_accs"]
    x = np.arange(5)
    w = 0.35
    ax3.bar(x - w / 2, c_l2, w, color=C["l2"], alpha=0.65, label="L2 Mod-64")
    ax3.bar(x + w / 2, c_b6, w, color=C["padic"], alpha=0.92, label="6-Bit Tower")
    for i in range(5):
        ax3.text(i + w / 2, c_b6[i] + 1.5, f"{c_b6[i]:.0f}%", ha="center", fontsize=7.6, fontweight="bold", color=C["padic"])
    ax3.axhline(50, color="#78716c", ls="--", lw=0.9, alpha=0.7)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"c{i}\n(bit {i}→{i+1})" for i in range(5)], fontsize=8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("H1 Linear Probe Acc (%)", fontsize=9)
    ax3.set_title("H1 Decodes All 5 Binary Carries (99–100%)", fontsize=10.0, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=7.8, loc="lower right", frameon=True, facecolor=BG)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def make_sec_hyperbolic_addition(results_dir: str, out_path: str):
    """4-panel visual walkthrough of the exact 4-stage Poincare addition circuit from saved weights."""
    import torch.nn.functional as F

    m = ExoticModArithModel("hyperbolic_poincare", mod=59)
    m.load_state_dict(torch.load(os.path.join(results_dir, "checkpoints_exotic_mod59", "hyperbolic_poincare.pt"), map_location="cpu", weights_only=True))
    m.eval()

    a_g = torch.arange(59).repeat_interleave(59)
    b_g = torch.arange(59).repeat(59)
    y_g = (a_g.numpy() + b_g.numpy()) % 59

    with torch.no_grad():
        E = m.embed_tokens()
        x = torch.cat([E[a_g], E[b_g]], dim=-1)
        z1 = m.fc1(x)
        h1 = F.gelu(z1)
        h2 = m._to_poincare(F.gelu(m.fc2(h1))).numpy()
        U = m._to_poincare(m.prototypes).numpy()

    z1_np = z1.numpy()
    h1_np = h1.numpy()

    def fft_map_norm(H_flat):
        H = H_flat.reshape(59, 59, -1).astype(np.float64)
        Hc = H - H.mean((0, 1), keepdims=True)
        pw = np.sum(np.abs(np.fft.fft2(Hc, axes=(0, 1))) ** 2, axis=2)
        pw[0, 0] = 0.0
        pw = np.fft.fftshift(pw)
        # Dynamic range of 3 orders of magnitude relative to peak -> makes 0.0006% cancellation visibly pitch-black!
        return np.log10(pw / (pw.max() + 1e-12) + 1e-3)

    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.2), facecolor=BG)

    # Panel A: GeLU_1 operating in its exact quadratic Taylor regime
    ax = axes[0]
    z_samp = z1_np[::8, ::8].ravel()
    h_samp = h1_np[::8, ::8].ravel()
    z_lin = np.linspace(-0.34, 0.40, 200)
    h_quad = 0.5 * z_lin + (1.0 / math.sqrt(2 * math.pi)) * (z_lin ** 2)
    h_line = 0.5 * z_lin

    ax.scatter(z_samp, h_samp, s=8, color=C["hyp"], alpha=0.25, label="Actual H1 neurons")
    ax.plot(z_lin, h_line, color="#94a3b8", ls=":", lw=1.6, label="Linear ½z (1.7% acc)")
    ax.plot(z_lin, h_quad, color=INK, ls="--", lw=2.1, label="Parabola ½z + c·z² (100%!)")
    ax.set_xlim(-0.34, 0.40)
    ax.set_ylim(-0.07, 0.27)
    ax.set_xlabel("Layer-1 Pre-Activation z₁", fontsize=8.8)
    ax.set_ylabel("Activation GeLU(z₁)", fontsize=8.8)
    ax.set_title("1 · Layer 1 = Exact z² Mixer\n(std(z₁) = 0.106 → 0% higher-order)", fontsize=9.6, fontweight="bold", pad=8)
    _clean_ax(ax)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor=BG)

    # Panel B: H1 2D-FFT (Axes + Sum + Diff soup)
    ax = axes[1]
    ax.imshow(fft_map_norm(h1_np), cmap="magma", vmin=-3.0, vmax=0.0, origin="lower", aspect="equal")
    ax.set_title("2 · H1 2D-FFT (Raw z² Mix)\n90.4% axes · 4.8% sum · 4.8% diff", fontsize=9.6, fontweight="bold", pad=8)
    ax.set_xlabel("Frequency ω_b", fontsize=8.8)
    ax.set_ylabel("Frequency ω_a", fontsize=8.8)
    ax.set_xticks([]); ax.set_yticks([])

    # Panel C: H2 2D-FFT (99.998% Pure Sum Diagonal — pitch black everywhere else!)
    ax = axes[2]
    ax.imshow(fft_map_norm(h2), cmap="magma", vmin=-3.0, vmax=0.0, origin="lower", aspect="equal")
    ax.set_title("3 · H2 2D-FFT (Exact Cancellation)\n99.998% sum diag · 4 pure dots!", fontsize=9.6, fontweight="bold", color=C["hyp"], pad=8)
    ax.set_xlabel("Frequency ω_b", fontsize=8.8)
    ax.set_xticks([]); ax.set_yticks([])

    # Panel D: 2D k=11 slice of H2(a, b) landing directly on Prototypes U + worked example (7 + 18 = 25)
    ax = axes[3]
    u_mean = U.mean(0, keepdims=True)
    Uc = U - u_mean
    _, _, Vt = np.linalg.svd(Uc, full_matrices=False)
    U_2d = Uc @ Vt[:2].T
    H2_2d = (h2 - u_mean) @ Vt[:2].T

    colors = plt.cm.hsv(np.linspace(0, 1, 59, endpoint=False))
    ax.scatter(H2_2d[:, 0], H2_2d[:, 1], c=colors[y_g], s=9, alpha=0.35, label="3,481 H2(a,b) outputs")
    ax.scatter(U_2d[:, 0], U_2d[:, 1], c=colors, s=46, edgecolors=INK, lw=0.75, zorder=5, label="59 Prototypes U_r")

    # Highlight a worked example: all pairs summing to r = 25 (e.g. 7 + 18) land directly on U_25!
    ex_r = 25
    ex_pt = U_2d[ex_r]
    ax.scatter([ex_pt[0]], [ex_pt[1]], s=150, facecolor="none", edgecolor=C["hyp"], lw=2.2, zorder=6)
    ax.annotate("H2(7, 18) → U₂₅\n(d_ℍ = 0.010)", xy=(ex_pt[0], ex_pt[1]), xytext=(0.0, 0.06),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=C["hyp"],
                arrowprops=dict(arrowstyle="->", color=C["hyp"], lw=1.4))

    ax.set_aspect("equal")
    ax.set_xlim(-0.27, 0.27)
    ax.set_ylim(-0.27, 0.27)
    ax.set_xlabel("Toroidal Circle PC 1 (k=11)", fontsize=8.8)
    ax.set_ylabel("Toroidal Circle PC 2 (k=11)", fontsize=8.8)
    ax.set_title("4 · Hyperbolic Voronoi Readout\nd_ℍ(true)=0.010 vs 0.242 (24× margin)", fontsize=9.6, fontweight="bold", pad=8)
    _clean_ax(ax)
    ax.legend(fontsize=7.2, loc="center", bbox_to_anchor=(0.5, 0.34), frameon=True, facecolor=BG, edgecolor=GRID)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_sec_euclidean_proto(results_dir: str, out_path: str):
    """3-panel figure for Bounded Euclidean Prototype Ball:
      Panel A: Solid tanh-ball Voronoi geometry (straight flat cells + free radial depth)
      Panel B: Acid-Test Benchmark Showdown (mod59 30%, S5 non-abelian, Tree depth-radius corr)
      Panel C: The Grokking vs. Fact-Memorization Trade-Off (steps to 100%, log scale)
    """
    from scipy.spatial import Voronoi

    with open(os.path.join(results_dir, "poincare_acid_test.json")) as f:
        acid = json.load(f)
    with open(os.path.join(results_dir, "fact_memorization.json")) as f:
        mem = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6), facecolor=BG, gridspec_kw={"width_ratios": [0.95, 1.15, 1.15]})

    # Panel A: Solid tanh-Ball + Flat Euclidean Voronoi Cells
    th = np.linspace(0, 2 * np.pi, 300)
    R_ball = 0.92
    ax1.fill(R_ball * np.cos(th), R_ball * np.sin(th), color=C["eproto"], alpha=0.07)
    ax1.plot(R_ball * np.cos(th), R_ball * np.sin(th), color=C["eproto"], lw=2.2, ls="--")

    # Concentric radial guides showing free depth (unlike hollow RMSNorm!)
    for rad in [0.35, 0.65]:
        ax1.plot(rad * np.cos(th), rad * np.sin(th), color="#cbd5e1", lw=0.85, ls=":")

    # Clean ring + center prototype pins to draw exact flat Voronoi cells
    pts = [[0.0, 0.0]]
    for ang in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        pts.append([0.38 * math.cos(ang), 0.38 * math.sin(ang)])
    for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False) + 0.25:
        pts.append([0.74 * math.cos(ang), 0.74 * math.sin(ang)])
    # Add outer mirror ring so all inner Voronoi ridges are finite
    for ang in np.linspace(0, 2 * np.pi, 18, endpoint=False):
        pts.append([1.55 * math.cos(ang), 1.55 * math.sin(ang)])
    pts_arr = np.array(pts)
    vor = Voronoi(pts_arr)
    for v_idx in vor.ridge_vertices:
        if -1 in v_idx:
            continue
        p0, p1 = vor.vertices[v_idx[0]], vor.vertices[v_idx[1]]
        if np.hypot(*p0) <= R_ball + 0.05 and np.hypot(*p1) <= R_ball + 0.05:
            ax1.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C["eproto"], alpha=0.55, lw=1.1)

    inner = pts_arr[:19]
    ax1.scatter(inner[1:, 0], inner[1:, 1], s=32, color=C["eproto"], edgecolors="white", lw=0.8, zorder=5)
    ax1.scatter([0], [0], s=60, color=INK, edgecolors="white", lw=1.0, zorder=6)
    ax1.text(0, 0.11, "Root (r≈0.08)", ha="center", fontsize=7.6, fontweight="bold", color=INK)
    ax1.text(0, -1.07, "Solid tanh-ball (‖x‖ < 0.92) · flat Voronoi pins", ha="center", fontsize=8.0, fontweight="bold", color=C["eproto"])
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.08, 1.08)
    ax1.set_ylim(-1.14, 1.04)
    ax1.axis("off")
    ax1.set_title("Flat Voronoi Inside Solid tanh-Ball", fontsize=10.3, fontweight="bold", color=C["eproto"], pad=6)

    # Panel B: Acid-Test Benchmark Showdown
    mod30_l2 = np.mean([r["best_te"] for r in acid["mod59_30pct"]["l2_dot"]]) * 100
    mod30_ep = np.mean([r["best_te"] for r in acid["mod59_30pct"]["euclidean_proto"]]) * 100
    mod30_hy = np.mean([r["best_te"] for r in acid["mod59_30pct"]["hyperbolic_poincare"]]) * 100

    s5_l2 = acid["s5_40pct"]["l2_dot"][0]["best_te"] * 100
    s5_ep = acid["s5_40pct"]["euclidean_proto"][0]["best_te"] * 100
    s5_hy = acid["s5_40pct"]["hyperbolic_poincare"][0]["best_te"] * 100

    tr_l2 = np.mean([r["extra"]["depth_radius_corr"] for r in acid["tree_lca_63"]["l2_dot"]]) * 100
    tr_ep = np.mean([r["extra"]["depth_radius_corr"] for r in acid["tree_lca_63"]["euclidean_proto"]]) * 100
    tr_hy = np.mean([r["extra"]["depth_radius_corr"] for r in acid["tree_lca_63"]["hyperbolic_poincare"]]) * 100

    cats = ["Mod-59 (30% data)\nTest Acc (%)", "Non-Abelian S₅\nTest Acc (%)", "Binary Tree LCA\nDepth–Radius r (×100)"]
    x = np.arange(3)
    w = 0.25
    v_l2 = [mod30_l2, s5_l2, tr_l2]
    v_ep = [mod30_ep, s5_ep, tr_ep]
    v_hy = [mod30_hy, s5_hy, tr_hy]

    ax2.bar(x - w, v_l2, w, color=C["l2"], alpha=0.85, label="L2 Dot-Product")
    ax2.bar(x, v_ep, w, color=C["eproto"], alpha=0.95, label="Euclidean Proto (Control)")
    ax2.bar(x + w, v_hy, w, color=C["hyp"], alpha=0.85, label="Hyperbolic Poincaré")
    for i in range(3):
        ax2.text(i - w, v_l2[i] + 2, f"{v_l2[i]:.0f}", ha="center", fontsize=7.5, color=C["l2"], fontweight="bold")
        ax2.text(i, v_ep[i] + 2, f"{v_ep[i]:.0f}", ha="center", fontsize=7.8, color=C["eproto"], fontweight="bold")
        ax2.text(i + w, v_hy[i] + 2, f"{v_hy[i]:.0f}", ha="center", fontsize=7.5, color=C["hyp"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Score / Correlation (×100)", fontsize=9)
    ax2.set_title("Acid Test: Proto Beats Both L2 & Poincaré", fontsize=10.3, fontweight="bold", pad=8)
    _clean_ax(ax2)
    ax2.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor=BG)

    # Panel C: The Memorization vs. Grokking Speed Inversion (Steps to 100%, log scale)
    tasks = ["1,024 Random Facts\n(Memorize 100%)", "2,500 Random Facts\n(Memorize 100%)", "Mod-59 Addition\n(Grok 99–100% Test)"]
    s_l2 = [mem["entity_rel_1024"]["with_reg"]["l2_dot"]["s100"], mem["random_pairs_2500"]["with_reg"]["l2_dot"]["s100"], 725]
    s_ep = [mem["entity_rel_1024"]["with_reg"]["euclidean_proto"]["s100"], mem["random_pairs_2500"]["with_reg"]["euclidean_proto"]["s100"], 225]
    s_hy = [mem["entity_rel_1024"]["with_reg"]["hyperbolic_poincare"]["s100"], mem["random_pairs_2500"]["with_reg"]["hyperbolic_poincare"]["s100"], 200]

    ax3.bar(x - w, s_l2, w, color=C["l2"], alpha=0.85, label="L2 Dot-Product")
    ax3.bar(x, s_ep, w, color=C["eproto"], alpha=0.95, label="Euclidean Proto")
    ax3.bar(x + w, s_hy, w, color=C["hyp"], alpha=0.85, label="Hyperbolic Poincaré")
    for i in range(3):
        ax3.text(i - w, s_l2[i] * 1.12, f"{s_l2[i]}", ha="center", fontsize=7.5, color=C["l2"], fontweight="bold")
        ax3.text(i, s_ep[i] * 1.12, f"{s_ep[i]}", ha="center", fontsize=7.8, color=C["eproto"], fontweight="bold")
        ax3.text(i + w, s_hy[i] * 1.12, f"{s_hy[i]}", ha="center", fontsize=7.5, color=C["hyp"], fontweight="bold")
    ax3.set_yscale("log")
    ax3.set_ylim(15, 2400)
    ax3.set_xticks(x)
    ax3.set_xticklabels(tasks, fontsize=8.0)
    ax3.set_ylabel("Training Steps to Solve (log, lower = faster)", fontsize=8.8)
    ax3.set_title("Speed Inversion: 8–11× Slower Memorizing, 4× Faster Grokking", fontsize=9.8, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor=BG)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Interleaved Norms: Odd = L2, Even = Mexican-Hat
# ---------------------------------------------------------------------------

def make_sec_interleaved(results_dir: str, out_path: str):
    from interleaved_norms import InterleavedNormModel

    with open(os.path.join(results_dir, "interleaved_norms.json")) as f:
        res = json.load(f)

    # Load coord_interleaved_well checkpoint to plot real empirical even vs odd coordinate distributions
    m_well = InterleavedNormModel("coord_interleaved_well", mod=59)
    m_well.load_state_dict(torch.load(
        os.path.join(results_dir, "checkpoints_interleaved", "coord_interleaved_well.pt"),
        map_location="cpu",
    ))
    with torch.no_grad():
        E_well = m_well.embed_tokens().numpy()
    even_vals = E_well[:, 0::2].ravel()
    odd_vals = E_well[:, 1::2].ravel()

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.4, 4.7), facecolor=BG,
        gridspec_kw={"width_ratios": [1.05, 1.15, 1.10]},
    )

    # Panel A: Empirical Double-Well Even Coords (exact +-1) vs Smooth L2 Odd Coords
    bins = np.linspace(-2.2, 2.2, 56)
    ax1.hist(odd_vals, bins=bins, density=True, color=C["l2"], alpha=0.40, edgecolor=C["l2"], lw=0.7, label="Odd dims (L2-RMSNorm)")
    ax1.hist(even_vals, bins=bins, density=True, color=C["mex"], alpha=0.80, edgecolor=C["mex"], lw=0.7, label="Even dims (Mex-Hat well)")
    # Overlay scaled double-well potential V(x) = (x^2 - 1)^2 on twin y-axis
    ax1_r = ax1.twinx()
    xs = np.linspace(-1.75, 1.75, 200)
    V = (xs ** 2 - 1.0) ** 2
    ax1_r.plot(xs, V, color=C["inter"], ls="--", lw=1.8, label="V(x) = (x² − 1)²")
    ax1_r.set_ylim(-0.08, 2.4)
    ax1_r.set_ylabel("Mexican-Hat Potential V(x)", fontsize=8.2, color=C["inter"])
    ax1_r.tick_params(axis="y", colors=C["inter"], labelsize=8)
    ax1_r.spines["top"].set_visible(False)

    ax1.axvline(-1.0, color=C["mex"], ls=":", lw=1.0, alpha=0.7)
    ax1.axvline(1.0, color=C["mex"], ls=":", lw=1.0, alpha=0.7)
    ax1.set_xlim(-2.1, 2.1)
    ax1.set_ylim(0, 5.4)
    ax1.set_xlabel("Learned Embedding Coordinate Value", fontsize=9)
    ax1.set_ylabel("Empirical Density (Coord-Well)", fontsize=8.8)
    ax1.set_title("A. Even = Exact ±1 Spikes vs. Odd = Smooth L₂", fontsize=10.1, fontweight="bold", pad=8)
    _clean_ax(ax1)
    h1_l, l1_l = ax1.get_legend_handles_labels()
    h1_r, l1_r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1_l + h1_r, l1_l + l1_r, loc="upper center", fontsize=7.2, frameon=True, facecolor=BG, edgecolor=GRID)

    # Panel B: Causal Ablation (Zero Even E, Zero Even H1, Zero Odd H1) -> 3 Regimes!
    modes = ["coord_interleaved_pair", "coord_interleaved_well", "token_interleaved"]
    m_labels = ["Coord-Pair\n(Evasion)", "Coord-Well\n(Symbiosis)", "Token-Parity\n(Chimera)"]
    drop_ev_e = [res[m]["ablate_drop_even_acc"]["E"] for m in modes]
    drop_ev_h1 = [res[m]["ablate_drop_even_acc"]["H1"] for m in modes]
    drop_od_h1 = [res[m]["ablate_drop_odd_acc"]["H1"] for m in modes]

    x = np.arange(3)
    w = 0.25
    ax2.bar(x - w, drop_ev_e, w, color=C["mex"], alpha=0.88, label="Zero Even E")
    ax2.bar(x, drop_ev_h1, w, color=C["inter"], alpha=0.92, label="Zero Even H1")
    ax2.bar(x + w, drop_od_h1, w, color=C["l2"], alpha=0.88, label="Zero Odd H1")
    for i in range(3):
        ax2.text(i - w, drop_ev_e[i] + 2.2, f"{drop_ev_e[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=C["mex"])
        ax2.text(i, drop_ev_h1[i] + 2.2, f"{drop_ev_h1[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=C["inter"])
        ax2.text(i + w, drop_od_h1[i] + 2.2, f"{drop_od_h1[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=C["l2"])

    ax2.axhline(100 / 59, color="#78716c", ls="--", lw=1.0, alpha=0.75)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Test Acc After Zeroing Subspace (%)", fontsize=8.8)
    ax2.set_title("B. Causal Ablation: Evasion → Symbiosis → Chimera", fontsize=10.1, fontweight="bold", pad=8)
    _clean_ax(ax2)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID)

    # Panel C: H1 -> L2 Stitching Collapse (sQ / W / MLP)
    st_sq = [res[m]["stitch_vs_l2"]["h1_sq"] for m in modes]
    st_w = [res[m]["stitch_vs_l2"]["h1_w"] for m in modes]
    st_mlp = [res[m]["stitch_vs_l2"]["h1_mlp"] for m in modes]

    ax3.bar(x - w, st_sq, w, color=C["inter"], alpha=0.95, label="sQ (Scale+Rot)")
    ax3.bar(x, st_w, w, color=C["inter"], alpha=0.40, edgecolor=C["inter"], lw=0.9, label="Linear W")
    ax3.bar(x + w, st_mlp, w, color="#1c1917", alpha=0.22, edgecolor="#1c1917", lw=0.9, hatch="///", label="Nonlinear MLP")
    for i in range(3):
        ax3.text(i - w, st_sq[i] + 2.2, f"{st_sq[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=C["inter"])
        ax3.text(i, st_w[i] + 2.2, f"{st_w[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#701a75")
        ax3.text(i + w, st_mlp[i] + 2.2, f"{st_mlp[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=INK)

    ax3.annotate(
        "Defeats even 2-layer MLP!",
        xy=(2 + w, st_mlp[2] + 7),
        xytext=(1.28, 46),
        fontsize=7.8,
        fontweight="bold",
        color=C["inter"],
        arrowprops=dict(arrowstyle="->", color=C["inter"], lw=1.2),
    )
    ax3.axhline(100 / 59, color="#78716c", ls="--", lw=1.0, alpha=0.75)
    ax3.set_xticks(x)
    ax3.set_xticklabels(m_labels, fontsize=8.4, fontweight="bold")
    ax3.set_ylim(0, 114)
    ax3.set_ylabel("H1 → L₂ Stitched Test Accuracy (%)", fontsize=8.8)
    ax3.set_title("C. Layer-1 Stitching vs. L₂ Reference", fontsize=10.1, fontweight="bold", pad=8)
    _clean_ax(ax3)
    ax3.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base, "results")
    assets_dir = os.path.join(base, "docs", "assets")
    os.makedirs(assets_dir, exist_ok=True)

    make_exotic_overview(results_dir, os.path.join(assets_dir, "exotic_overview.png"))
    make_sec_hyperbolic(results_dir, os.path.join(assets_dir, "sec_hyperbolic.png"))
    make_sec_hyperbolic_addition(results_dir, os.path.join(assets_dir, "sec_hyperbolic_addition.png"))
    make_sec_euclidean_proto(results_dir, os.path.join(assets_dir, "sec_euclidean_proto.png"))
    make_sec_mexican_hat(results_dir, os.path.join(assets_dir, "sec_mexican_hat.png"))
    make_sec_interleaved(results_dir, os.path.join(assets_dir, "sec_interleaved.png"))
    make_sec_orbital_shells(results_dir, os.path.join(assets_dir, "sec_orbital_shells.png"))
    make_sec_torus_topk(results_dir, os.path.join(assets_dir, "sec_torus_topk.png"))
    make_sec_randers_astroid(results_dir, os.path.join(assets_dir, "sec_randers_astroid.png"))
    make_sec_nuclear_clock(results_dir, os.path.join(assets_dir, "sec_nuclear_clock.png"))
    make_sec_padic_mod64(results_dir, os.path.join(assets_dir, "sec_padic_mod64.png"))
    print("Generated all 11 reworked figures in", assets_dir)


if __name__ == "__main__":
    main()
