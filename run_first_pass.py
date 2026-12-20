"""First-pass PRH counterexample experiment on modular addition (a + b) mod n.

Trains a suite of models varying norm functions (L2, Nuclear/S1, L1, L_inf,
non-Euclidean readout, anisotropic L2 control) to ~100% test accuracy, then
measures cross-model alignment (CKA, Procrustes R^2, Automorphism-Max CKA)
and direct intermixing / stitching accuracy under orthogonal+scaling vs linear maps.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ModelConfig, ModArithModel, compute_regularization
from metrics import (
    linear_cka,
    procrustes_r2,
    linear_r2,
    automorphism_max_embedding_alignment,
    geometry_summary,
    stitch_embeddings,
    stitch_hidden,
)


def make_dataset(mod: int, train_frac: float = 0.5, split_seed: int = 42):
    a_all = torch.arange(mod).repeat_interleave(mod)
    b_all = torch.arange(mod).repeat(mod)
    y_all = (a_all + b_all) % mod

    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(mod * mod, generator=g)
    n_train = int(mod * mod * train_frac)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    return (
        a_all[tr_idx], b_all[tr_idx], y_all[tr_idx],
        a_all[te_idx], b_all[te_idx], y_all[te_idx],
    )


def default_configs(mod: int, steps: int = 4500) -> list[ModelConfig]:
    return [
        # 1-2. Same-architecture L2 Euclidean baseline (two seeds)
        ModelConfig(
            name="l2_gelu_s0", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l2", hid_norm="rms_l2", act="gelu",
            readout="dot", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4,
            lr=3e-3, steps=steps, seed=0,
        ),
        ModelConfig(
            name="l2_gelu_s1", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l2", hid_norm="rms_l2", act="gelu",
            readout="dot", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4,
            lr=3e-3, steps=steps, seed=1,
        ),
        # 3. Nuclear norm (Schatten-1) on embeddings + ReLU + no norm -> 1D line / low-rank topology break
        ModelConfig(
            name="nuclear_relu", mod=mod, d_emb=32, d_hid=256,
            emb_norm="none", hid_norm="none", act="relu",
            readout="dot", reg_type="nuclear", reg_emb=3e-2, reg_mlp=2e-4,
            lr=3e-3, steps=steps, seed=2,
        ),
        # 4. L1 norm + L1 regularization -> cross-polytope / sparse axis-aligned geometry
        ModelConfig(
            name="l1_polytope", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l1", hid_norm="rms_l1", act="relu",
            readout="dot", reg_type="l1", reg_emb=3e-3, reg_mlp=5e-4,
            lr=3e-3, steps=steps, seed=3,
        ),
        # 5. L_inf hypercube norm + smooth L_inf regularization (pushes embeddings onto hypercube corners)
        ModelConfig(
            name="linf_hypercube", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_linf", hid_norm="rms_linf", act="tanh",
            readout="dot", reg_type="linf", reg_emb=1e-2, reg_mlp=3e-3,
            lr=3e-3, steps=steps, seed=4,
        ),
        # 6. Non-Euclidean negative L1 distance readout
        ModelConfig(
            name="neg_l1_readout", mod=mod, d_emb=32, d_hid=256,
            emb_norm="rms_l1", hid_norm="rms_l1", act="relu",
            readout="neg_l1", reg_type="l1", reg_emb=2e-3, reg_mlp=3e-4,
            lr=3e-3, steps=steps, seed=5,
        ),
        # 7. Diagnostic control: Anisotropic L2 (should break s*Q, pass general linear W)
        ModelConfig(
            name="aniso_l2_ctrl", mod=mod, d_emb=32, d_hid=256,
            emb_norm="none", hid_norm="none", act="gelu",
            readout="dot", reg_type="aniso_l2", reg_emb=3e-4, reg_mlp=1e-4,
            lr=3e-3, steps=steps, seed=6,
        ),
    ]


def train_model(cfg: ModelConfig, data, device: torch.device) -> tuple[ModArithModel, dict]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    a_tr, b_tr, y_tr, a_te, b_te, y_te = [t.to(device) for t in data]
    model = ModArithModel(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    t0 = time.time()
    best_te_acc = 0.0
    history = []

    for step in range(1, cfg.steps + 1):
        model.train()
        opt.zero_grad()
        logits = model(a_tr, b_tr)
        ce = F.cross_entropy(logits, y_tr)
        reg = compute_regularization(model)
        loss = ce + reg
        loss.backward()
        opt.step()

        if step % 500 == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                tr_acc = (logits.argmax(-1) == y_tr).float().mean().item()
                te_logits = model(a_te, b_te)
                te_loss = F.cross_entropy(te_logits, y_te).item()
                te_acc = (te_logits.argmax(-1) == y_te).float().mean().item()
                best_te_acc = max(best_te_acc, te_acc)
                history.append((step, ce.item(), tr_acc, te_loss, te_acc))

    elapsed = time.time() - t0
    model.eval()
    with torch.no_grad():
        tr_acc = (model(a_tr, b_tr).argmax(-1) == y_tr).float().mean().item()
        te_acc = (model(a_te, b_te).argmax(-1) == y_te).float().mean().item()
        E = model.embed_tokens()
        H_te = model.encode(a_te, b_te)
        e_geom = geometry_summary(E)
        h_geom = geometry_summary(H_te)

    print(
        f"[{cfg.name:16s}] train={tr_acc*100:5.1f}% test={te_acc*100:5.1f}% "
        f"| E eff_rank={e_geom['eff_rank']:4.2f} (r95={e_geom['rank_95']:2d}) "
        f"l1/√d·l2={e_geom['l1_over_sqrt_d_l2']:.2f} rad_cv={e_geom['radial_cv']:.2f} "
        f"| H eff_rank={h_geom['eff_rank']:5.2f} | {elapsed:.1f}s"
    )
    info = {
        "config": cfg.to_dict(),
        "train_acc": tr_acc,
        "test_acc": te_acc,
        "best_test_acc": best_te_acc,
        "elapsed_s": elapsed,
        "emb_geom": e_geom,
        "hid_geom": h_geom,
        "history": history,
    }
    return model, info


def plot_diagnostics(models: dict[str, ModArithModel], results: dict, mod: int, out_path: str):
    names = list(models.keys())
    n_m = len(names)

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, max(n_m, 4), height_ratios=[1.1, 1.0, 1.2], hspace=0.45, wspace=0.35)

    # Row 0: 2D PCA of token embeddings E colored by residue 0..mod-1
    cmap = plt.cm.hsv
    colors = cmap(np.linspace(0, 1, mod, endpoint=False))
    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[0, i])
        E = models[name].embed_tokens().detach().cpu().numpy()
        Ec = E - E.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(Ec, full_matrices=False)
        proj = Ec @ Vt[:2].T
        ax.scatter(proj[:, 0], proj[:, 1], c=colors, s=22, edgecolors="k", linewidths=0.25)
        # Connect 0->1->...->mod-1 lightly to show order/wrap-around
        ax.plot(proj[:, 0], proj[:, 1], color="gray", alpha=0.25, linewidth=0.7)
        acc = results["models"][name]["test_acc"] * 100
        er = results["models"][name]["emb_geom"]["eff_rank"]
        ax.set_title(f"{name}\nacc={acc:.1f}% effR={er:.1f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 1: Singular value spectra (log scale) for E and H
    ax_sv_e = fig.add_subplot(gs[1, : max(n_m // 2, 2)])
    ax_sv_h = fig.add_subplot(gs[1, max(n_m // 2, 2) :])
    for name in names:
        E = models[name].embed_tokens().detach().cpu().numpy()
        Ec = E - E.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Ec, compute_uv=False)
        ax_sv_e.plot(sv / (sv[0] + 1e-12), marker="o", markersize=2.5, label=name)
    ax_sv_e.set_yscale("log")
    ax_sv_e.set_ylim(1e-4, 1.5)
    ax_sv_e.set_title("Token Embedding E: Normalized Singular Values")
    ax_sv_e.set_xlabel("Index")
    ax_sv_e.legend(fontsize=7, ncol=2)

    # Bar chart: E alignment & stitching against baseline l2_gelu_s0
    ref = names[0]
    x = np.arange(n_m)
    w = 0.2
    aut_cka = [results["pairwise"][f"{ref}->{nm}"]["emb"]["aut_max_cka"] for nm in names]
    emb_st_orth = [results["pairwise"][f"{ref}->{nm}"]["stitch_emb_orth_aut"] for nm in names]
    hid_st_orth = [results["pairwise"][f"{ref}->{nm}"]["stitch_hid_orth"]["acc"] for nm in names]
    hid_st_lin = [results["pairwise"][f"{ref}->{nm}"]["stitch_hid_lin"]["acc"] for nm in names]

    ax_sv_h.bar(x - 1.5 * w, aut_cka, w, label="E Aut-Max CKA")
    ax_sv_h.bar(x - 0.5 * w, emb_st_orth, w, label="E Stitch (sQ+Aut)")
    ax_sv_h.bar(x + 0.5 * w, hid_st_orth, w, label="H Stitch (sQ)")
    ax_sv_h.bar(x + 1.5 * w, hid_st_lin, w, label="H Stitch (Linear W)")
    ax_sv_h.set_xticks(x)
    ax_sv_h.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax_sv_h.set_ylim(0, 1.05)
    ax_sv_h.set_title(f"Intermixing vs Reference ({ref})")
    ax_sv_h.legend(fontsize=7)

    # Row 2: 3 Heatmaps (Aut-Max E CKA, E Stitch sQ+Aut, H Stitch sQ)
    matrices = [
        ("E: Aut-Max Linear CKA", np.array([[results["pairwise"][f"{a}->{b}"]["emb"]["aut_max_cka"] for b in names] for a in names])),
        ("E Stitch Acc (sQ + Aut)", np.array([[results["pairwise"][f"{a}->{b}"]["stitch_emb_orth_aut"] for b in names] for a in names])),
        ("H Stitch Acc (sQ only)", np.array([[results["pairwise"][f"{a}->{b}"]["stitch_hid_orth"]["acc"] for b in names] for a in names])),
        ("H Stitch Acc (Linear W)", np.array([[results["pairwise"][f"{a}->{b}"]["stitch_hid_lin"]["acc"] for b in names] for a in names])),
    ]
    ncols = max(n_m, 4)
    # Place 4 heatmaps evenly in Row 2 using subgridspec
    sub_gs = gs[2, :].subgridspec(1, 4, wspace=0.35)
    for idx, (title, mat) in enumerate(matrices):
        ax = fig.add_subplot(sub_gs[0, idx])
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(n_m))
        ax.set_yticks(range(n_m))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(names, fontsize=7)
        for r in range(n_m):
            for c in range(n_m):
                val = mat[r, c]
                ax.text(
                    c, r, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.5, color="black" if val > 0.6 else "white",
                )

    fig.suptitle(f"PRH Counterexamples on (a + b) mod {mod}", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", type=int, default=59)
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of model names to run")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    data = make_dataset(args.mod)
    a_tr, b_tr, y_tr, a_te, b_te, y_te = [t.to(device) for t in data]

    configs = default_configs(args.mod, steps=args.steps)
    if args.only:
        wanted = set(x.strip() for x in args.only.split(",") if x.strip())
        configs = [c for c in configs if c.name in wanted]
    models: dict[str, ModArithModel] = {}
    results: dict = {"mod": args.mod, "models": {}, "pairwise": {}}

    print(f"=== Training {len(configs)} models on (a + b) mod {args.mod} ({args.steps} steps, {args.device}) ===")
    for cfg in configs:
        model, info = train_model(cfg, data, device)
        models[cfg.name] = model
        results["models"][cfg.name] = info

    print("\n=== Computing Pairwise Alignment & Model Stitching ===")
    names = list(models.keys())
    H_te_cache = {nm: models[nm].encode(a_te, b_te).detach().cpu().numpy() for nm in names}
    E_cache = {nm: models[nm].embed_tokens().detach().cpu().numpy() for nm in names}

    for na in names:
        for nb in names:
            emb_align = automorphism_max_embedding_alignment(E_cache[na], E_cache[nb], args.mod)
            hid_cka = linear_cka(H_te_cache[na], H_te_cache[nb])
            hid_proc = procrustes_r2(H_te_cache[na], H_te_cache[nb])
            hid_lin = linear_r2(H_te_cache[na], H_te_cache[nb], alpha=1e-2)

            st_emb_orth_raw = stitch_embeddings(
                models[na], models[nb], a_te, b_te, y_te, args.mod,
                method="orth_scale", allow_automorphism=False,
            )
            st_emb_orth_aut = stitch_embeddings(
                models[na], models[nb], a_te, b_te, y_te, args.mod,
                method="orth_scale", allow_automorphism=True,
            )
            st_emb_lin_aut = stitch_embeddings(
                models[na], models[nb], a_te, b_te, y_te, args.mod,
                method="linear", allow_automorphism=True,
            )
            st_hid_orth = stitch_hidden(
                models[na], models[nb], a_tr, b_tr, a_te, b_te, y_te, method="orth_scale"
            )
            st_hid_lin = stitch_hidden(
                models[na], models[nb], a_tr, b_tr, a_te, b_te, y_te, method="linear"
            )

            results["pairwise"][f"{na}->{nb}"] = {
                "emb": emb_align,
                "hid_cka": hid_cka,
                "hid_procrustes_r2": hid_proc,
                "hid_linear_r2": hid_lin,
                "stitch_emb_orth_raw": st_emb_orth_raw,
                "stitch_emb_orth_aut": st_emb_orth_aut,
                "stitch_emb_lin_aut": st_emb_lin_aut,
                "stitch_hid_orth": st_hid_orth,
                "stitch_hid_lin": st_hid_lin,
            }

    # Print crisp summary table vs l2_gelu_s0
    ref = names[0]
    print(f"\n=== Summary vs Reference ({ref}) ===")
    header = (
        f"{'Target':16s} | {'TestAcc':>7s} | {'E CKA(aut)':>10s} | {'E R2(sQ,aut)':>12s} | "
        f"{'E St(sQ,aut)':>12s} | {'E St(W,aut)':>11s} | {'H CKA':>6s} | {'H St(sQ)':>8s} | {'H St(W)':>8s}"
    )
    print(header)
    print("-" * len(header))
    for nm in names:
        p = results["pairwise"][f"{ref}->{nm}"]
        acc = results["models"][nm]["test_acc"] * 100
        print(
            f"{nm:16s} | {acc:6.1f}% | {p['emb']['aut_max_cka']:10.3f} | "
            f"{p['emb']['aut_max_procrustes_r2']:12.3f} | "
            f"{p['stitch_emb_orth_aut']*100:11.1f}% | {p['stitch_emb_lin_aut']*100:10.1f}% | "
            f"{p['hid_cka']:6.3f} | {p['stitch_hid_orth']['acc']*100:7.1f}% | "
            f"{p['stitch_hid_lin']['acc']*100:7.1f}%"
        )

    json_path = os.path.join(args.out_dir, f"first_pass_mod{args.mod}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    plot_path = os.path.join(args.out_dir, f"first_pass_mod{args.mod}.png")
    plot_diagnostics(models, results, args.mod, plot_path)
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved Plot -> {plot_path}")


if __name__ == "__main__":
    main()
