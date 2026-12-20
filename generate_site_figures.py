"""Generate publication-grade figures for the GitHub Pages explainer site (docs/assets/)."""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BG = "#faf9f6"
INK = "#1c1917"
MUTED = "#57534e"
GRID = "#e7e5e4"

COLORS = {
    "l2": "#2563eb",
    "l1": "#dc2626",
    "linf": "#0d9488",
    "nuclear": "#7c3aed",
    "aniso": "#d97706",
    "neg_l1": "#db2777",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica Neue"],
    "axes.edgecolor": "#d6d3d1",
    "axes.linewidth": 0.9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})


def _style_3d_ax(ax, title: str, subtitle: str, color: str):
    ax.set_facecolor(BG)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_zlim(-1.25, 1.25)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    # Subtle coordinate axes
    for v in ([1.28, 0, 0], [0, 1.28, 0], [0, 0, 1.28]):
        ax.plot([-v[0], v[0]], [-v[1], v[1]], [-v[2], v[2]], color="#a8a29e", lw=0.85, alpha=0.55, ls="--")
    ax.view_init(elev=22, azim=36)
    ax.text2D(0.5, 0.99, title, transform=ax.transAxes, ha="center", va="top", fontsize=12, fontweight="bold", color=color)
    ax.text2D(0.5, 0.90, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=9, color=MUTED)


def make_unit_balls_3d(out_path: str):
    fig = plt.figure(figsize=(15.5, 4.3), facecolor=BG)

    # 1. L1 Cross-Polytope (Octahedron)
    ax1 = fig.add_subplot(1, 4, 1, projection="3d")
    verts_oct = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    faces_oct = [
        [verts_oct[0], verts_oct[2], verts_oct[4]],
        [verts_oct[0], verts_oct[3], verts_oct[4]],
        [verts_oct[1], verts_oct[2], verts_oct[4]],
        [verts_oct[1], verts_oct[3], verts_oct[4]],
        [verts_oct[0], verts_oct[2], verts_oct[5]],
        [verts_oct[0], verts_oct[3], verts_oct[5]],
        [verts_oct[1], verts_oct[2], verts_oct[5]],
        [verts_oct[1], verts_oct[3], verts_oct[5]],
    ]
    poly1 = Poly3DCollection(faces_oct, facecolors=COLORS["l1"], alpha=0.22, edgecolors=COLORS["l1"], linewidths=1.35)
    ax1.add_collection3d(poly1)
    ax1.scatter(verts_oct[:, 0], verts_oct[:, 1], verts_oct[:, 2], color=COLORS["l1"], s=34, zorder=5)
    _style_3d_ax(ax1, r"$L_1$ Cross-Polytope", "Sharp corners on axes → sparse", COLORS["l1"])

    # 2. L2 Euclidean Sphere
    ax2 = fig.add_subplot(1, 4, 2, projection="3d")
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 32)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax2.plot_surface(xs, ys, zs, color=COLORS["l2"], alpha=0.20, edgecolor="none", shade=True)
    ax2.plot_wireframe(xs, ys, zs, rstride=6, cstride=6, color=COLORS["l2"], alpha=0.45, linewidth=0.7)
    _style_3d_ax(ax2, r"$L_2$ Euclidean Sphere", "Isotropic → O(d) rotation invariant", COLORS["l2"])

    # 3. L_inf Hypercube
    ax3 = fig.add_subplot(1, 4, 3, projection="3d")
    s = 0.82
    r = [-s, s]
    corners = np.array([[x, y, z] for x in r for y in r for z in r])
    faces_cube = [
        [[-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s]],
        [[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]],
        [[-s, -s, -s], [s, -s, -s], [s, -s, s], [-s, -s, s]],
        [[-s, s, -s], [s, s, -s], [s, s, s], [-s, s, s]],
        [[-s, -s, -s], [-s, s, -s], [-s, s, s], [-s, -s, s]],
        [[s, -s, -s], [s, s, -s], [s, s, s], [s, -s, s]],
    ]
    poly3 = Poly3DCollection(faces_cube, facecolors=COLORS["linf"], alpha=0.18, edgecolors=COLORS["linf"], linewidths=1.35)
    ax3.add_collection3d(poly3)
    ax3.scatter(corners[:, 0], corners[:, 1], corners[:, 2], color=COLORS["linf"], s=28, zorder=5)
    _style_3d_ax(ax3, r"$L_\infty$ Hypercube", "Corners at (±c, ±c, ±c) → dense signs", COLORS["linf"])

    # 4. Anisotropic L2 Ellipsoid
    ax4 = fig.add_subplot(1, 4, 4, projection="3d")
    ax4.plot_surface(1.18 * xs, 0.62 * ys, 0.34 * zs, color=COLORS["aniso"], alpha=0.22, edgecolor="none", shade=True)
    ax4.plot_wireframe(1.18 * xs, 0.62 * ys, 0.34 * zs, rstride=6, cstride=6, color=COLORS["aniso"], alpha=0.45, linewidth=0.7)
    _style_3d_ax(ax4, r"Anisotropic $L_2$ Ellipsoid", "Breaks sQ rotation; keeps linear GL(d)", COLORS["aniso"])

    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.04)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def make_norm_spectrum_figure(results_dir: str, out_path: str):
    with open(os.path.join(results_dir, "first_pass_mod59.json")) as f:
        fp = json.load(f)
    with open(os.path.join(results_dir, "nuclear_sweep_mod59.json")) as f:
        nuc = json.load(f)
    with open(os.path.join(results_dir, "linf_tune_mod59.json")) as f:
        linf = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Phase space (Hidden Effective Rank vs Embedding Sparsity/Hypercube index)
    points = [
        ("L2 Sphere (s0)", fp["models"]["l2_gelu_s0"]["hid_geom"]["eff_rank"], fp["models"]["l2_gelu_s0"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["l2"], (-18, 12)),
        ("L2 Sphere (s1)", fp["models"]["l2_gelu_s1"]["hid_geom"]["eff_rank"], fp["models"]["l2_gelu_s1"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["l2"], (-18, -18)),
        ("L1 Cross-Polytope", fp["models"]["l1_polytope"]["hid_geom"]["eff_rank"], fp["models"]["l1_polytope"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["l1"], (10, -4)),
        ("Neg-L1 Readout", fp["models"]["neg_l1_readout"]["hid_geom"]["eff_rank"], fp["models"]["neg_l1_readout"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["neg_l1"], (-42, -18)),
        ("Anisotropic L2", fp["models"]["aniso_l2_ctrl"]["hid_geom"]["eff_rank"], fp["models"]["aniso_l2_ctrl"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["aniso"], (10, -4)),
        ("Nuclear S1 (0.03)", fp["models"]["nuclear_relu"]["hid_geom"]["eff_rank"], fp["models"]["nuclear_relu"]["emb_geom"]["l1_over_sqrt_d_l2"], COLORS["nuclear"], (-6, 13)),
        ("L∞ Hypercube (1e-3)", 134.84, 0.89, COLORS["linf"], (-115, -16)),
        ("L∞ Hypercube (mixed)", 122.34, 0.93, COLORS["linf"], (-128, 7)),
    ]

    # Reference guide bands
    ax1.axhline(1.0, color=COLORS["linf"], ls=":", lw=1.0, alpha=0.55)
    ax1.text(6.6, 0.988, "Exact hypercube {±1}^d  (= 1.00)", fontsize=8, color=COLORS["linf"], va="top")
    ax1.axhline(np.sqrt(2 / np.pi), color=COLORS["l2"], ls=":", lw=1.0, alpha=0.45)
    ax1.text(192, np.sqrt(2 / np.pi) - 0.012, "Isotropic Sphere (≈ 0.80)", fontsize=8, color=COLORS["l2"], va="top", ha="right")
    ax1.axhline(0.45, color=COLORS["l1"], ls=":", lw=1.0, alpha=0.4)
    ax1.text(192, 0.435, "Sparse L1 Polytope regime", fontsize=8, color=COLORS["l1"], va="top", ha="right")

    for label, x, y, col, offset in points:
        ax1.scatter(x, y, s=110, color=col, edgecolors="white", linewidth=1.4, zorder=4)
        ax1.annotate(
            label, (x, y), xytext=offset, textcoords="offset points",
            fontsize=8.5, fontweight="medium", color=col,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(6, 200)
    ax1.set_ylim(0.35, 1.03)
    ax1.set_xlabel("Hidden Layer Effective Rank (log scale)", fontsize=10, fontweight="medium")
    ax1.set_ylabel(r"Embedding Geometry Index  $\|e\|_1 / (\sqrt{d}\,\|e\|_2)$", fontsize=10, fontweight="medium")
    ax1.set_title("A. Learned Geometry Phase Space (All Models ≥ 98.9% Test Acc)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Stitching Collapse Comparison (sQ vs Unrestricted Linear W)
    # Use clean verified numbers across all runs
    nuc_04 = next(r for r in nuc if r["name"] == "nuc_0.40")
    linf_1 = next(r for r in linf if r["name"] == "linf_gelu_1e3")

    entries = [
        ("L2 s0 → L2 s1\n(same-norm control, H2)", fp["pairwise"]["l2_gelu_s0->l2_gelu_s1"]["stitch_hid_orth"]["acc"], fp["pairwise"]["l2_gelu_s0->l2_gelu_s1"]["stitch_hid_lin"]["acc"], COLORS["l2"]),
        ("L2 s0 → L∞ Hypercube\n(intermediate layer H1)", linf_1["h1_st_sq"], linf_1["h1_st_w"], COLORS["linf"]),
        ("L2 s0 → Aniso L2\n(metric-stretch control, H2)", fp["pairwise"]["l2_gelu_s0->aniso_l2_ctrl"]["stitch_hid_orth"]["acc"], fp["pairwise"]["l2_gelu_s0->aniso_l2_ctrl"]["stitch_hid_lin"]["acc"], COLORS["aniso"]),
        ("L2 s0 → Nuclear S1\n(rank-6 torus, H2)", nuc_04["h2_st_sq"], nuc_04["h2_st_w"], COLORS["nuclear"]),
        ("L2 s0 → L1 Polytope\n(sparse 9D code, H2)", fp["pairwise"]["l2_gelu_s0->l1_polytope"]["stitch_hid_orth"]["acc"], fp["pairwise"]["l2_gelu_s0->l1_polytope"]["stitch_hid_lin"]["acc"], COLORS["l1"]),
        ("L1 Polytope → L2 s0\n(reverse direction, H2)", fp["pairwise"]["l1_polytope->l2_gelu_s0"]["stitch_hid_orth"]["acc"], fp["pairwise"]["l1_polytope->l2_gelu_s0"]["stitch_hid_lin"]["acc"], COLORS["l1"]),
    ]

    y_pos = np.arange(len(entries))[::-1]
    h = 0.34
    sq_vals = [e[1] * 100 for e in entries]
    w_vals = [e[2] * 100 for e in entries]
    bar_cols = [e[3] for e in entries]

    bars_sq = ax2.barh(y_pos + h / 2, sq_vals, height=h, color=bar_cols, alpha=0.92, label="Scaling + Rotation (sQ)")
    bars_w = ax2.barh(y_pos - h / 2, w_vals, height=h, color=bar_cols, alpha=0.32, edgecolor=bar_cols, linewidth=1.1, label="Unrestricted Linear (W)")

    for bar, val in zip(bars_sq, sq_vals):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8.5, fontweight="bold", color=INK)
    for bar, val in zip(bars_w, w_vals):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=8, color=MUTED)

    ax2.axvline(100 / 59, color="#78716c", ls="--", lw=1.0, alpha=0.7)
    ax2.text(100 / 59 + 1.2, -0.58, "Chance (1.7%)", fontsize=7.8, color=MUTED)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Stitched Held-Out Test Accuracy (%)", fontsize=10, fontweight="medium")
    ax2.set_title("B. Model Stitching: Scaling+Rotation (sQ) vs Linear (W)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor=BG, edgecolor=GRID)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def make_stitching_heatmaps(results_dir: str, out_path: str):
    with open(os.path.join(results_dir, "first_pass_mod59.json")) as f:
        fp = json.load(f)

    # Filter strictly to generalizing models (>98.5% test accuracy)
    valid = ["l2_gelu_s0", "l2_gelu_s1", "nuclear_relu", "l1_polytope", "neg_l1_readout", "aniso_l2_ctrl"]
    labels = ["L2 s0", "L2 s1", "Nuclear S1", "L1 Polytope", "Neg-L1 Head", "Aniso L2"]
    n = len(valid)

    mat_sq = np.array([[fp["pairwise"][f"{a}->{b}"]["stitch_hid_orth"]["acc"] * 100 for b in valid] for a in valid])
    mat_w = np.array([[fp["pairwise"][f"{a}->{b}"]["stitch_hid_lin"]["acc"] * 100 for b in valid] for a in valid])
    mat_cka = np.array([[fp["pairwise"][f"{a}->{b}"]["hid_cka"] for b in valid] for a in valid])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), facecolor=BG)
    specs = [
        ("Hidden Linear CKA", mat_cka, 0.0, 1.0, "{:.2f}", "magma"),
        ("Hidden Stitch Acc: sQ Only (%)", mat_sq, 0.0, 100.0, "{:.0f}%", "viridis"),
        ("Hidden Stitch Acc: Linear W (%)", mat_w, 0.0, 100.0, "{:.0f}%", "viridis"),
    ]

    for ax, (title, mat, vmin, vmax, fmt, cmap) in zip(axes, specs):
        im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.8)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel("Target Decoder Model", fontsize=9, color=MUTED)
        if ax is axes[0]:
            ax.set_ylabel("Source Encoder Model", fontsize=9, color=MUTED)
        mid = 0.55 * (vmax - vmin) + vmin
        for r in range(n):
            for c in range(n):
                val = mat[r, c]
                ax.text(
                    c, r, fmt.format(val), ha="center", va="center",
                    fontsize=8.5, fontweight="bold",
                    color="#111827" if val > mid else "#fafaf9",
                )
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(
        "Pairwise Intermixing Across All 6 Generalizing Models on (a + b) mod 59  (Test Acc ≥ 98.9%)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_circuit_audit_figure(results_dir: str, out_path: str):
    """Render matching editorial-styled circuit audit figure from saved checkpoints + JSON."""
    import torch
    from models import ModArithModel
    from circuit_audit import audit_configs

    json_path = os.path.join(results_dir, "circuit_audit_mod59.json")
    ckpt_dir = os.path.join(results_dir, "checkpoints_mod59")
    with open(json_path) as f:
        data = json.load(f)

    mod = data["mod"]
    cfgs = {c.name: c for c in audit_configs(mod)}
    names = ["l2_gelu", "bilinear_clock", "nuclear_relu", "l1_polytope", "linf_gelu", "line_1d_relu"]
    pretty = {
        "l2_gelu": "L2 Sphere",
        "bilinear_clock": "Bilinear Clock",
        "nuclear_relu": "Nuclear S1",
        "l1_polytope": "L1 Polytope",
        "linf_gelu": "L∞ Hypercube",
        "line_1d_relu": "1D Line + ReLU",
    }
    line_colors = {
        "l2_gelu": COLORS["l2"],
        "bilinear_clock": "#0284c7",
        "nuclear_relu": COLORS["nuclear"],
        "l1_polytope": COLORS["l1"],
        "linf_gelu": COLORS["linf"],
        "line_1d_relu": "#b45309",
    }

    a_grid = torch.arange(mod).repeat_interleave(mod)
    b_grid = torch.arange(mod).repeat(mod)
    H1_grids = {}
    fft_maps = {}
    with torch.no_grad():
        for nm in names:
            m = ModArithModel(cfgs[nm])
            m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{nm}.pt"), map_location="cpu", weights_only=True))
            m.eval()
            H1 = m.encode_h1(a_grid, b_grid).numpy().reshape(mod, mod, -1).astype(np.float64)
            H1_grids[nm] = H1
            Hc = H1 - H1.mean(axis=(0, 1), keepdims=True)
            Hf = np.fft.fft2(Hc, axes=(0, 1))
            power = np.sum(np.abs(Hf) ** 2, axis=2)
            power[0, 0] = 0.0
            fft_maps[nm] = np.fft.fftshift(power)

    n_m = len(names)
    fig = plt.figure(figsize=(16.5, 11.0), facecolor=BG)
    gs = fig.add_gridspec(3, n_m, height_ratios=[1.0, 1.0, 1.25], hspace=0.44, wspace=0.22)

    # Row 0: Top-variance H1 neuron 59x59 activation grid
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[0, i])
        H1 = H1_grids[nm]
        top_idx = int(np.argmax(H1.std(axis=(0, 1))))
        ax.imshow(H1[:, :, top_idx], cmap="RdBu_r", origin="lower", aspect="equal")
        r2s = data["models"][nm]["fourier"]["h1_fft"]["sum_invariance_r2"]
        acc = data["models"][nm]["train"]["test_acc"] * 100
        ax.set_title(f"{pretty[nm]} ({acc:.1f}%)\nTop H1 neuron · sum R²={r2s:.2f}", fontsize=8.8, fontweight="bold", color=line_colors[nm])
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("H1(a, b) Grid", fontsize=9.5, fontweight="bold")

    # Row 1: 2D DFT log magnitude spectrum
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(np.log10(fft_maps[nm] + 1e-6), cmap="magma", origin="lower", aspect="equal")
        h1f = data["models"][nm]["fourier"]["h1_fft"]
        ax.set_title(f"2D FFT · diag={h1f['diag_sum_frac']*100:.0f}% · diff={h1f['antidiag_diff_frac']*100:.0f}%", fontsize=8.3, color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_ylabel("H1 2D Spectrum", fontsize=9.5, fontweight="bold")

    # Row 2: 3 mechanistic comparison panels
    sub = gs[2, :].subgridspec(1, 3, wspace=0.28)

    # Panel A: Causal Fourier Truncation Ablation
    ax_ab = fig.add_subplot(sub[0, 0])
    ks = [1, 2, 3, 5, 8, 12, 20, mod // 2]
    for nm in names:
        ys = [data["models"][nm]["fourier"]["ablation_curve"][str(k)] * 100 for k in ks]
        lw = 2.8 if nm in ("line_1d_relu", "l1_polytope") else 1.9
        ax_ab.plot(ks, ys, marker="o", linewidth=lw, markersize=4.5, color=line_colors[nm], label=pretty[nm])
    ax_ab.set_xlabel("Top-K Embedding Fourier Modes Kept", fontsize=9.2)
    ax_ab.set_ylabel("Held-Out Test Accuracy (%)", fontsize=9.2)
    ax_ab.set_title("A. Causal Fourier Truncation Ablation", fontsize=10.5, fontweight="bold", pad=8)
    ax_ab.set_ylim(-4, 106)
    ax_ab.grid(True, color=GRID, linewidth=0.7)
    ax_ab.spines["top"].set_visible(False)
    ax_ab.spines["right"].set_visible(False)
    ax_ab.legend(fontsize=7.8, loc="center right", frameon=True, facecolor=BG, edgecolor=GRID)

    # Panel B: Latent Variable Probes on H1 (Sum vs Diff)
    ax_pr = fig.add_subplot(sub[0, 1])
    x = np.arange(n_m)
    w = 0.34
    sum_p = [data["models"][nm]["probes"]["h1_probe_sum_acc"] * 100 for nm in names]
    diff_p = [data["models"][nm]["probes"]["h1_probe_diff_acc"] * 100 for nm in names]
    ax_pr.bar(x - w / 2, sum_p, w, color="#2563eb", alpha=0.88, label="Sum probe: (a+b) mod 59")
    ax_pr.bar(x + w / 2, diff_p, w, color="#d97706", alpha=0.88, label="Diff probe: (a−b) mod 59")
    ax_pr.set_xticks(x)
    ax_pr.set_xticklabels([pretty[nm] for nm in names], rotation=24, ha="right", fontsize=8.2)
    ax_pr.set_ylabel("Held-Out Linear Probe Acc (%)", fontsize=9.2)
    ax_pr.set_ylim(0, 122)
    ax_pr.set_title("B. H1 Latent Variable Probes (Clock vs Pizza)", fontsize=10.5, fontweight="bold", pad=8)
    ax_pr.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax_pr.spines["top"].set_visible(False)
    ax_pr.spines["right"].set_visible(False)
    ax_pr.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID)

    # Panel C: Nonlinear MLP Stitching vs Linear W vs sQ on H1 -> L2 Sphere
    ax_st = fig.add_subplot(sub[0, 2])
    w3 = 0.25
    sq_v = [data["models"][nm]["stitching_vs_l2_gelu"]["h1_rev_sq"] * 100 for nm in names]
    w_v = [data["models"][nm]["stitching_vs_l2_gelu"]["h1_rev_w"] * 100 for nm in names]
    mlp_v = [data["models"][nm]["stitching_vs_l2_gelu"]["h1_rev_mlp"] * 100 for nm in names]
    ax_st.bar(x - w3, sq_v, w3, color="#dc2626", alpha=0.88, label="Scaling + Rotation (sQ)")
    ax_st.bar(x, w_v, w3, color="#7c3aed", alpha=0.75, label="Unrestricted Linear (W)")
    ax_st.bar(x + w3, mlp_v, w3, color="#0d9488", alpha=0.88, label="Nonlinear 2-Layer MLP")
    ax_st.set_xticks(x)
    ax_st.set_xticklabels([pretty[nm] for nm in names], rotation=24, ha="right", fontsize=8.2)
    ax_st.set_ylabel("Stitched Test Accuracy (%)", fontsize=9.2)
    ax_st.set_ylim(0, 124)
    ax_st.set_title("C. H1 → L2 Sphere: Does a Nonlinear Map Fix It?", fontsize=10.5, fontweight="bold", pad=8)
    ax_st.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax_st.spines["top"].set_visible(False)
    ax_st.spines["right"].set_visible(False)
    ax_st.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID)

    fig.suptitle("Mechanistic Circuitry Audit: Separating Coordinate Geometry from True Algorithmic Divergence", fontsize=13, fontweight="bold", y=0.985)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base, "results")
    assets_dir = os.path.join(base, "docs", "assets")
    os.makedirs(assets_dir, exist_ok=True)

    make_unit_balls_3d(os.path.join(assets_dir, "unit_balls_3d.png"))
    make_norm_spectrum_figure(results_dir, os.path.join(assets_dir, "norm_spectrum.png"))
    make_stitching_heatmaps(results_dir, os.path.join(assets_dir, "stitching_heatmaps.png"))
    make_circuit_audit_figure(results_dir, os.path.join(assets_dir, "circuit_audit.png"))
    print("Generated figures in", assets_dir)


if __name__ == "__main__":
    main()
