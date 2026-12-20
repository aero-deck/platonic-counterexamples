"""Follow-up PRH counterexample experiments:
1. Nuclear norm sweep (pushing rank 6 -> rank 2 -> rank 1 line topology break)
2. L_inf hypercube grokking tuning
3. Composite modulus (mod 64) suite with layer-1 (h1) + layer-2 (h2) stitching
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import ModelConfig, ModArithModel
from metrics import (
    linear_cka,
    automorphism_max_embedding_alignment,
    stitch_embeddings,
    stitch_hidden,
)
from run_first_pass import make_dataset, train_model


def eval_vs_ref(ref_name: str, models: dict[str, ModArithModel], info_map: dict, data, mod: int):
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    ref_m = models[ref_name]
    E_ref = ref_m.embed_tokens().detach().cpu().numpy()
    H1_ref = ref_m.encode_h1(a_te, b_te).detach().cpu().numpy()
    H2_ref = ref_m.encode(a_te, b_te).detach().cpu().numpy()

    rows = []
    for nm, m in models.items():
        E_m = m.embed_tokens().detach().cpu().numpy()
        H1_m = m.encode_h1(a_te, b_te).detach().cpu().numpy()
        H2_m = m.encode(a_te, b_te).detach().cpu().numpy()

        emb_al = automorphism_max_embedding_alignment(E_ref, E_m, mod)
        st_e_sq = stitch_embeddings(ref_m, m, a_te, b_te, y_te, mod, method="orth_scale", allow_automorphism=True)
        st_e_w = stitch_embeddings(ref_m, m, a_te, b_te, y_te, mod, method="linear", allow_automorphism=True)

        h1_cka = linear_cka(H1_ref, H1_m)
        st_h1_sq = stitch_hidden(ref_m, m, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h1")["acc"]
        st_h1_w = stitch_hidden(ref_m, m, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h1")["acc"]

        h2_cka = linear_cka(H2_ref, H2_m)
        st_h2_sq = stitch_hidden(ref_m, m, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h2")["acc"]
        st_h2_w = stitch_hidden(ref_m, m, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h2")["acc"]

        rows.append({
            "name": nm,
            "test_acc": info_map[nm]["test_acc"],
            "e_eff_rank": info_map[nm]["emb_geom"]["eff_rank"],
            "e_rank95": info_map[nm]["emb_geom"]["rank_95"],
            "wrap_ratio": info_map[nm]["emb_geom"]["wrap_to_adj_ratio"],
            "l1_l2": info_map[nm]["emb_geom"]["l1_over_sqrt_d_l2"],
            "e_aut_cka": emb_al["aut_max_cka"],
            "e_st_sq": st_e_sq,
            "e_st_w": st_e_w,
            "h1_cka": h1_cka,
            "h1_st_sq": st_h1_sq,
            "h1_st_w": st_h1_w,
            "h2_cka": h2_cka,
            "h2_st_sq": st_h2_sq,
            "h2_st_w": st_h2_w,
        })
    return rows


def print_table(title: str, rows: list[dict]):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Model':18s} | {'Acc':>6s} | {'E_r95':>5s} | {'Wrap/Adj':>8s} | {'L1/√dL2':>7s} | "
        f"{'E_CKA':>5s} | {'E_sQ':>6s} | {'H1_CKA':>6s} | {'H1_sQ':>6s} | {'H1_W':>6s} | "
        f"{'H2_sQ':>6s} | {'H2_W':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:18s} | {r['test_acc']*100:5.1f}% | {r['e_rank95']:5d} | "
            f"{r['wrap_ratio']:8.2f} | {r['l1_l2']:7.2f} | "
            f"{r['e_aut_cka']:5.3f} | {r['e_st_sq']*100:5.1f}% | "
            f"{r['h1_cka']:6.3f} | {r['h1_st_sq']*100:5.1f}% | {r['h1_st_w']*100:5.1f}% | "
            f"{r['h2_st_sq']*100:5.1f}% | {r['h2_st_w']*100:5.1f}%"
        )


def run_nuclear_sweep(device: torch.device, out_dir: str):
    mod = 59
    data = [t.to(device) for t in make_dataset(mod)]
    cfgs = [
        ModelConfig(name="l2_gelu_s0", mod=mod, emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4, steps=3500, seed=0),
        ModelConfig(name="l2_gelu_s1", mod=mod, emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4, steps=3500, seed=1),
    ]
    for reg_e in [0.03, 0.08, 0.15, 0.25, 0.40]:
        cfgs.append(
            ModelConfig(
                name=f"nuc_{reg_e:.2f}", mod=mod,
                emb_norm="none", hid_norm="none", act="relu",
                reg_type="nuclear", reg_emb=reg_e, reg_mlp=2e-4,
                lr=3e-3, steps=4500, seed=2,
            )
        )

    models, infos = {}, {}
    for c in cfgs:
        m, info = train_model(c, data, device)
        models[c.name] = m
        infos[c.name] = info

    rows = eval_vs_ref("l2_gelu_s0", models, infos, data, mod)
    print_table("Nuclear Norm Sweep on mod 59 (vs l2_gelu_s0)", rows)

    # Plot PCA of embeddings across nuclear sweep
    nuc_names = [c.name for c in cfgs if c.name.startswith("nuc_")]
    fig, axes = plt.subplots(1, len(nuc_names), figsize=(3.4 * len(nuc_names), 3.4))
    colors = plt.cm.hsv(np.linspace(0, 1, mod, endpoint=False))
    for ax, nm in zip(axes, nuc_names):
        E = models[nm].embed_tokens().detach().cpu().numpy()
        Ec = E - E.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
        proj = Ec @ Vt[:2].T
        ax.scatter(proj[:, 0], proj[:, 1], c=colors, s=22, edgecolors="k", linewidths=0.25)
        ax.plot(proj[:, 0], proj[:, 1], color="gray", alpha=0.3, linewidth=0.8)
        r = next(x for x in rows if x["name"] == nm)
        ax.set_title(f"{nm}\nacc={r['test_acc']*100:.1f}% r95={r['e_rank95']} wrap={r['wrap_ratio']:.1f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Nuclear Norm Sweep: Token Embedding Collapse", fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(out_dir, "nuclear_sweep_mod59.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(out_dir, "nuclear_sweep_mod59.json"), "w") as f:
        json.dump(rows, f, indent=2)


def run_linf_tune(device: torch.device, out_dir: str):
    mod = 59
    data = [t.to(device) for t in make_dataset(mod)]
    cfgs = [
        ModelConfig(name="l2_gelu_s0", mod=mod, emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4, steps=3500, seed=0),
        ModelConfig(name="linf_gelu_1e3", mod=mod, emb_norm="rms_linf", hid_norm="rms_linf", act="gelu", reg_type="linf", reg_emb=1e-3, reg_mlp=3e-4, steps=5000, seed=4),
        ModelConfig(name="linf_gelu_3e3", mod=mod, emb_norm="rms_linf", hid_norm="rms_linf", act="gelu", reg_type="linf", reg_emb=3e-3, reg_mlp=1e-3, steps=5000, seed=4),
        ModelConfig(name="linf_tanh_3e3", mod=mod, emb_norm="rms_linf", hid_norm="rms_linf", act="tanh", reg_type="linf", reg_emb=3e-3, reg_mlp=1e-3, steps=5000, seed=4),
        ModelConfig(name="linf_tanh_none_mlp", mod=mod, emb_norm="rms_linf", hid_norm="rms_l2", act="gelu", reg_type="linf", reg_emb=3e-3, reg_mlp=3e-4, steps=5000, seed=4),
    ]
    models, infos = {}, {}
    for c in cfgs:
        m, info = train_model(c, data, device)
        models[c.name] = m
        infos[c.name] = info
    rows = eval_vs_ref("l2_gelu_s0", models, infos, data, mod)
    print_table("L_inf Hypercube Tuning on mod 59", rows)
    with open(os.path.join(out_dir, "linf_tune_mod59.json"), "w") as f:
        json.dump(rows, f, indent=2)


def run_mod64(device: torch.device, out_dir: str):
    mod = 64
    data = [t.to(device) for t in make_dataset(mod)]
    cfgs = [
        ModelConfig(name="l2_gelu_s0", mod=mod, emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4, steps=4500, seed=0),
        ModelConfig(name="l2_gelu_s1", mod=mod, emb_norm="rms_l2", hid_norm="rms_l2", act="gelu", reg_type="l2", reg_emb=1e-3, reg_mlp=3e-4, steps=4500, seed=1),
        ModelConfig(name="nuclear_relu", mod=mod, emb_norm="none", hid_norm="none", act="relu", reg_type="nuclear", reg_emb=0.10, reg_mlp=2e-4, steps=4500, seed=2),
        ModelConfig(name="l1_polytope", mod=mod, emb_norm="rms_l1", hid_norm="rms_l1", act="relu", reg_type="l1", reg_emb=3e-3, reg_mlp=5e-4, steps=4500, seed=3),
        ModelConfig(name="linf_gelu", mod=mod, emb_norm="rms_linf", hid_norm="rms_linf", act="gelu", reg_type="linf", reg_emb=3e-3, reg_mlp=1e-3, steps=5000, seed=4),
        ModelConfig(name="aniso_l2_ctrl", mod=mod, emb_norm="none", hid_norm="none", act="gelu", reg_type="aniso_l2", reg_emb=3e-4, reg_mlp=1e-4, steps=4500, seed=6),
    ]
    models, infos = {}, {}
    for c in cfgs:
        m, info = train_model(c, data, device)
        models[c.name] = m
        infos[c.name] = info
    rows = eval_vs_ref("l2_gelu_s0", models, infos, data, mod)
    print_table("Composite Modulus (mod 64) Suite (vs l2_gelu_s0)", rows)
    with open(os.path.join(out_dir, "mod64_suite.json"), "w") as f:
        json.dump(rows, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True, choices=["nuclear", "linf", "mod64", "all"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    if args.exp in ("nuclear", "all"):
        run_nuclear_sweep(device, args.out_dir)
    if args.exp in ("linf", "all"):
        run_linf_tune(device, args.out_dir)
    if args.exp in ("mod64", "all"):
        run_mod64(device, args.out_dir)


if __name__ == "__main__":
    main()
