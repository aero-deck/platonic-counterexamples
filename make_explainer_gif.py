"""Generate a crisp, self-contained animated explainer GIF (docs/assets/explainer.gif).

Tells the full story in 3 looping acts (~11 seconds):
  Act 1: Changing the norm morphs the unit ball (L1 -> L2 -> L_inf -> Poincare) & shifts rank
  Act 2: Model stitching ("brain transplant") collapses even under nonlinear MLP for top counterexamples
  Act 3: Three distinct mechanisms on the exact same modular addition task
"""

from __future__ import annotations

import io
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

BG = "#faf9f6"
INK = "#1c1917"
MUTED = "#57534e"
GRID = "#e7e5e4"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "text.color": INK,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})


def _lp_pts(p: float, n: int = 240):
    th = np.linspace(0, 2 * np.pi, n)
    ux, uy = np.cos(th), np.sin(th)
    if p >= 30:
        norm = np.maximum(np.abs(ux), np.abs(uy))
    else:
        norm = (np.abs(ux) ** p + np.abs(uy) ** p) ** (1.0 / p)
    return ux / norm, uy / norm


def _render_frame(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, facecolor=BG)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    plt.close(fig)
    return img


def make_act1_frame(t: float) -> Image.Image:
    """t in [0, 1]: 0.0->L1 (p=1), 0.35->L2 (p=2), 0.70->L_inf (p=32), 1.0->Hyperbolic disk."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4), facecolor=BG, gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Determine phase & color
    if t < 0.35:
        u = t / 0.35
        p = 1.0 + u * 1.0
        col = "#dc2626" if u < 0.5 else "#2563eb"
        name = "L1 Cross-Polytope (p=1)" if u < 0.3 else ("Morphing L1 → L2" if u < 0.75 else "L2 Euclidean Sphere (p=2)")
        rank_val = 9.0 + u * (63.4 - 9.0)
        sq_val = 3.0 + u * (100.0 - 3.0)
    elif t < 0.70:
        u = (t - 0.35) / 0.35
        p = 2.0 + (u ** 2) * 30.0
        col = "#2563eb" if u < 0.35 else "#0d9488"
        name = "L2 Euclidean Sphere (p=2)" if u < 0.25 else ("Morphing L2 → L∞" if u < 0.75 else "L∞ Hypercube (p=∞)")
        rank_val = 63.4 + u * (134.8 - 63.4)
        sq_val = 100.0 - u * (100.0 - 33.9)
    else:
        u = (t - 0.70) / 0.30
        p = 32.0
        col = "#be123c"
        name = "Hyperbolic Poincaré Ball (𝔹ᵈ)"
        rank_val = 134.8 + u * (4.6 - 134.8)
        sq_val = 33.9 + u * (1.8 - 33.9)

    # Left: Unit ball / Poincaré disk
    th = np.linspace(0, 2 * np.pi, 300)
    ax1.plot([-1.25, 1.25], [0, 0], color=GRID, lw=1.0)
    ax1.plot([0, 0], [-1.25, 1.25], color=GRID, lw=1.0)
    ax1.plot(np.cos(th), np.sin(th), color="#cbd5e1", ls="--", lw=1.1)

    if t < 0.75:
        bx, by = _lp_pts(p)
        ax1.fill(bx, by, color=col, alpha=0.18)
        ax1.plot(bx, by, color=col, lw=2.6)
        # Project 16 deterministic vectors
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False) + 0.17
        rx, ry = np.cos(ang), np.sin(ang)
        bias = (2.0 / p) ** 0.65 if p < 2 else (min(p, 16.0) / 2.0) ** (-0.35)
        sx, sy = np.sign(rx) * np.abs(rx) ** bias, np.sign(ry) * np.abs(ry) ** bias
        n = np.maximum(np.abs(sx), np.abs(sy)) if p >= 30 else (np.abs(sx) ** p + np.abs(sy) ** p) ** (1.0 / p)
        px, py = sx / n, sy / n
        ax1.scatter(px, py, s=28, facecolor="white", edgecolor=col, lw=1.8, zorder=5)
    else:
        ax1.fill(np.cos(th), np.sin(th), color=col, alpha=0.10)
        ax1.plot(np.cos(th), np.sin(th), color=col, lw=2.6)
        for a0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            D, rad = 1.4, math.sqrt(1.4**2 - 1)
            gx, gy = D * math.cos(a0) + rad * np.cos(th), D * math.sin(a0) + rad * np.sin(th)
            ins = gx**2 + gy**2 <= 0.995
            ax1.plot(gx[ins], gy[ins], color=col, alpha=0.35, lw=1.0)
        ax1.plot(0.40 * np.cos(th), 0.40 * np.sin(th), color=INK, lw=2.0)
        ax1.scatter(0.40 * np.cos(ang := np.linspace(0, 2*np.pi, 12, endpoint=False)), 0.40 * np.sin(ang),
                    s=32, facecolor="white", edgecolor=col, lw=1.8, zorder=5)

    ax1.set_aspect("equal")
    ax1.set_xlim(-1.28, 1.28)
    ax1.set_ylim(-1.28, 1.28)
    ax1.axis("off")
    ax1.set_title(name, fontsize=11, fontweight="bold", color=col, pad=6)

    # Right: Live gauges (Test Acc, Effective Rank, H1 sQ Stitch)
    ax2.set_xlim(0, 145)
    ax2.set_ylim(-0.6, 2.7)
    labels = ["H1 Stitch vs L2 (sQ)", "Hidden Eff. Rank", "Held-Out Test Acc"]
    vals = [sq_val, rank_val, 99.5 if t < 0.7 else 100.0]
    cols_b = [col, "#57534e", "#16a34a"]
    for i, (lbl, v, c) in enumerate(zip(labels, vals, cols_b)):
        ax2.barh(i, v, height=0.45, color=c, alpha=0.88)
        unit = "" if i == 1 else "%"
        ax2.text(v + 2.5, i, f"{v:.1f}{unit}", va="center", fontsize=9.5, fontweight="bold", color=c)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", color=GRID, lw=0.7)
    ax2.set_title("Same Task: (a + b) mod 59  ·  Different Geometry", fontsize=10.5, fontweight="bold", pad=8)

    fig.suptitle("Act 1 · Changing the Norm Reshapes Representations", fontsize=12.5, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return _render_frame(fig)


def make_act2_frame(step_frac: float) -> Image.Image:
    """Animate model stitching ('brain transplant') bars filling up."""
    fig, ax = plt.subplots(figsize=(9.2, 4.4), facecolor=BG)
    models = [
        ("L2 Sphere (same-norm control)", 100.0, 100.0, "#2563eb"),
        ("L1 Cross-Polytope (9D sparse)", 3.0, 65.0, "#dc2626"),
        ("2-Adic / 6-Bit Tower (mod 64)", 2.0, 31.4, "#15803d"),
        ("Mexican-Hat Pairwise (H1 bypass)", 2.0, 1.0, "#ea580c"),
        ("Hyperbolic Poincaré (4D torus)", 1.8, 1.8, "#be123c"),
    ]
    y = np.arange(len(models))[::-1]
    h = 0.32
    prog = min(1.0, step_frac * 1.35)
    for i, (nm, sq, mlp, col) in enumerate(models):
        yi = y[i]
        v_sq = sq * prog
        v_mlp = mlp * prog
        ax.barh(yi + h / 2, v_sq, height=h, color=col, alpha=0.92, label="Scaling + Rotation (sQ)" if i == 0 else None)
        ax.barh(yi - h / 2, v_mlp, height=h, color="#1c1917", alpha=0.22, edgecolor="#1c1917", hatch="///", label="Nonlinear 2-Layer MLP" if i == 0 else None)
        if prog > 0.7:
            ax.text(v_sq + 1.4, yi + h / 2, f"sQ: {sq:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=col)
            ax.text(v_mlp + 1.4, yi - h / 2, f"MLP: {mlp:.1f}%", va="center", fontsize=8.2, color=INK)

    ax.axvline(100 / 59, color="#78716c", ls="--", lw=1.1)
    ax.text(2.6, 4.42, "Random Chance (1.7%)", fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in models], fontsize=9.2, fontweight="bold")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Stitched Test Accuracy into L2 Decoder (%)", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#57534e", alpha=0.92, label="Scaling + Rotation (sQ)"),
        Patch(facecolor="#1c1917", alpha=0.22, edgecolor="#1c1917", hatch="///", label="Nonlinear 2-Layer MLP"),
    ], loc="lower right", fontsize=8.5, frameon=True, facecolor=BG, edgecolor=GRID)
    fig.suptitle("Act 2 · Brain-Transplant Stitching Collapses (Even With a Nonlinear MLP)", fontsize=12.5, fontweight="bold", y=0.96)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _render_frame(fig)


def make_act3_frame(highlight_idx: int) -> Image.Image:
    """Highlight 3 radically different mechanisms on the exact same task."""
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.4), facecolor=BG)
    cards = [
        ("Hyperbolic Poincaré\n(mod 59 · 100% Acc)", "#be123c",
         "• Rank-4 Clifford Torus\n  (r = 0.40 ± 0.00)\n• Exact Taylor z² in L1\n• L2 cancels 99.998%\n  into 24× prototype margin\n• MLP Stitch: 1.6%"),
        ("Mexican-Hat Ring-Zero\n(mod 59 · 100% Acc)", "#ea580c",
         "• Pairwise dist = 1.01\n• 22D nullspace decoy\n  hidden from Layer 1\n• Depth-inverted bypass:\n  98% acc WITHOUT GeLU₁\n• H1 MLP Stitch: 1.0%"),
        ("2-Adic / 6-Bit Tower\n(mod 64 · 93.8% Acc)", "#15803d",
         "• 95% energy on exact\n  powers {1,2,4,8,16,32}\n• Ultrametric binary tree\n• All 5 binary carries in H1\n  at 99.3–100.0% probe!\n• H1 sQ / W: 2% / 1%"),
    ]
    for i, (ax, (title, col, body)) in enumerate(zip(axes, cards)):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        is_hi = (i == highlight_idx)
        box = FancyBboxPatch(
            (0.03, 0.04), 0.94, 0.92,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="white" if is_hi else "#f5f4f0",
            edgecolor=col if is_hi else GRID,
            linewidth=2.8 if is_hi else 1.2,
        )
        ax.add_patch(box)
        ax.text(0.5, 0.85, title, ha="center", va="top", fontsize=9.8, fontweight="bold", color=col)
        ax.plot([0.12, 0.88], [0.68, 0.68], color=col if is_hi else GRID, lw=1.4)
        ax.text(0.09, 0.61, body, ha="left", va="top", fontsize=8.5, color=INK, linespacing=1.55)

    fig.suptitle("Act 3 · Same Modular Addition Task, Three Incompatible Circuits", fontsize=12.5, fontweight="bold", y=0.96)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _render_frame(fig)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    frames = []
    durations = []

    # Act 1: 18 smooth frames morphing norms
    for t in np.linspace(0.0, 1.0, 18):
        frames.append(make_act1_frame(float(t)))
        durations.append(240 if (abs(t) < 0.05 or abs(t - 0.35) < 0.04 or abs(t - 0.70) < 0.04 or t > 0.96) else 150)

    # Act 2: 10 frames animating stitching collapse + hold
    for k in range(10):
        frames.append(make_act2_frame((k + 1) / 7.0))
        durations.append(110 if k < 6 else 650)

    # Act 3: 3 highlighted mechanism cards, held 1.4s each
    for idx in range(3):
        frames.append(make_act3_frame(idx))
        durations.append(1400)

    out_docs = os.path.join(base, "docs", "assets", "explainer.gif")
    out_res = os.path.join(base, "results", "explainer.gif")
    for p in (out_docs, out_res):
        frames[0].save(
            p,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
    sz = os.path.getsize(out_docs) / 1024
    print(f"Saved {len(frames)}-frame GIF ({sz:.1f} KB) -> {out_docs} & {out_res}")


if __name__ == "__main__":
    main()
