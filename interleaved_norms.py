"""Interleaved Norm Experiments: Odd indices = L2, Even indices = Mexican-Hat!

Tests three natural interpretations of "odd = L2, even = Mexican-Hat" on (a + b) mod 59:
  1. coord_interleaved_pair : Even feature/neuron dims (0,2,4,...) get pairwise/ring Mexican-Hat;
                              Odd feature/neuron dims (1,3,5,...) get L2-RMSNorm + L2 decay.
  2. coord_interleaved_well : Even feature/neuron dims get elementwise double-well Mexican-Hat
                              ((|x_2j| - 1)^2 -> snaps to +-1); Odd dims get L2-RMSNorm + L2 decay.
  3. token_interleaved      : Even token IDs a in {0,2,4,...,58} get pairwise Mexican-Hat (no RMSNorm);
                              Odd token IDs a in {1,3,5,...,57} get L2-RMSNorm + L2 decay.

Runs full mechanistic diagnostics:
  - Does the network cheat (route 100% of math through odd L2 indices, ignoring even Mexican-Hat)?
  - Causal ablation of even vs. odd indices!
  - Layer-1 vs Layer-2 linearization & 2D-FFT decomposition
  - sQ / Linear W / Nonlinear MLP stitching vs. l2_baseline
"""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exotic_norms import ExoticModArithModel, RMSL2Norm
from run_first_pass import make_dataset
from metrics import stitch_hidden, linear_cka, geometry_summary
from dissect_mexican_poincare import linearize, poly_split


class OddOnlyRMSL2Norm(nn.Module):
    """Applies L2-RMSNorm ONLY to odd coordinate indices (1, 3, 5, ...).
    Even coordinate indices (0, 2, 4, ...) pass straight through unnormalized
    so the Mexican-Hat potential governs their geometry directly.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.odd_weight = nn.Parameter(torch.ones(dim // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        odd = x[..., 1::2]
        rms = torch.sqrt(odd.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out[..., 1::2] = (odd / rms) * self.odd_weight
        return out


class InterleavedNormModel(nn.Module):
    def __init__(self, mode: str, mod: int = 59, d_emb: int = 32, d_hid: int = 256):
        super().__init__()
        self.mode = mode
        self.mod = mod
        self.d_emb = d_emb
        self.d_hid = d_hid

        self.emb = nn.Embedding(mod, d_emb)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d_emb))

        if mode in ("coord_interleaved_pair", "coord_interleaved_well"):
            self.emb_norm = OddOnlyRMSL2Norm(d_emb)
            self.norm1 = OddOnlyRMSL2Norm(d_hid)
            self.norm2 = OddOnlyRMSL2Norm(d_hid)
        elif mode == "token_interleaved":
            # Odd tokens (1, 3, 5, ...) get RMSL2Norm; even tokens (0, 2, 4, ...) stay raw for Mexican-Hat!
            self.odd_tok_norm = RMSL2Norm(d_emb)
            self.norm1 = OddOnlyRMSL2Norm(d_hid)
            self.norm2 = OddOnlyRMSL2Norm(d_hid)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.fc1 = nn.Linear(2 * d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.head = nn.Linear(d_hid, mod)

    def embed_tokens(self) -> torch.Tensor:
        if self.mode == "token_interleaved":
            W = self.emb.weight
            out = W.clone()
            out[1::2] = self.odd_tok_norm(W[1::2])
            return out
        return self.emb_norm(self.emb.weight)

    def encode_h1_from_embeddings(self, ea: torch.Tensor, eb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ea, eb], dim=-1)
        return F.gelu(self.norm1(self.fc1(x)))

    def encode_h1(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        return self.encode_h1_from_embeddings(E[a], E[b])

    def decode_from_h1(self, h1: torch.Tensor) -> torch.Tensor:
        h2 = F.gelu(self.norm2(self.fc2(h1)))
        return self.head(h2)

    def encode(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h1 = self.encode_h1(a, b)
        return F.gelu(self.norm2(self.fc2(h1)))

    def decode(self, h2: torch.Tensor) -> torch.Tensor:
        return self.head(h2)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(a, b))

    def predict_classes(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1)


def compute_interleaved_loss(model: InterleavedNormModel, a: torch.Tensor, b: torch.Tensor, y: torch.Tensor):
    E = model.embed_tokens()
    E_raw = model.emb.weight
    h1 = model.encode_h1_from_embeddings(E[a], E[b])
    h2 = F.gelu(model.norm2(model.fc2(h1)))
    logits = model.head(h2)
    ce = F.cross_entropy(logits, y)

    mlp_params = [p for n, p in model.named_parameters() if not n.startswith("emb.") and p.ndim >= 2]
    mlp_l2 = sum(p.pow(2).sum() for p in mlp_params)

    if model.mode == "coord_interleaved_pair":
        # Odd coords -> L2; Even coords -> pairwise Mexican-Hat (dist=1) on E + ring-1 on H1/H2!
        E_even = E[:, 0::2]
        E_odd_raw = E_raw[:, 1::2]
        pd = torch.cdist(E_even, E_even, p=2.0)
        mask = ~torch.eye(model.mod, dtype=torch.bool, device=E.device)
        mex_e = (pd[mask] - 1.0).pow(2).mean()
        # Mexican-Hat ring potential on even hidden coordinates (normalized to target radius sqrt(d_even/2))
        r_h1 = torch.sqrt(h1[:, 0::2].pow(2).mean(dim=-1) + 1e-6)
        r_h2 = torch.sqrt(h2[:, 0::2].pow(2).mean(dim=-1) + 1e-6)
        mex_h = (r_h1 - 1.0).pow(2).mean() + (r_h2 - 1.0).pow(2).mean()
        reg = 4.0 * mex_e + 1.0 * mex_h + 1e-3 * E_odd_raw.pow(2).sum() + 3e-4 * mlp_l2

    elif model.mode == "coord_interleaved_well":
        # Odd coords -> L2; Even coords -> elementwise Mexican-Hat double-well (x^2 - 1)^2!
        E_even = E[:, 0::2]
        E_odd_raw = E_raw[:, 1::2]
        mex_e = (E_even.pow(2) - 1.0).pow(2).mean()
        mex_h = (h1[:, 0::2].pow(2) - 1.0).pow(2).mean() + (h2[:, 0::2].pow(2) - 1.0).pow(2).mean()
        reg = 2.0 * mex_e + 0.5 * mex_h + 1e-3 * E_odd_raw.pow(2).sum() + 3e-4 * mlp_l2

    elif model.mode == "token_interleaved":
        # Even token IDs -> pairwise Mexican-Hat (dist=1); Odd token IDs -> L2!
        E_even_tok = E[0::2]   # 30 even tokens
        E_odd_raw = E_raw[1::2]  # 29 odd tokens
        pd = torch.cdist(E_even_tok, E_even_tok, p=2.0)
        n_ev = E_even_tok.shape[0]
        mask = ~torch.eye(n_ev, dtype=torch.bool, device=E.device)
        mex_tok = (pd[mask] - 1.0).pow(2).mean()
        # Also keep H1/H2 even dims Mexican-Hat ring, odd dims L2
        r_h1 = torch.sqrt(h1[:, 0::2].pow(2).mean(dim=-1) + 1e-6)
        r_h2 = torch.sqrt(h2[:, 0::2].pow(2).mean(dim=-1) + 1e-6)
        mex_h = (r_h1 - 1.0).pow(2).mean() + (r_h2 - 1.0).pow(2).mean()
        reg = 4.0 * mex_tok + 1.0 * mex_h + 1e-3 * E_odd_raw.pow(2).sum() + 3e-4 * mlp_l2

    return ce, reg, logits


def mlp_stitch(ma, mb, data, layer="h1", steps=800) -> float:
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    with torch.no_grad():
        if layer == "h1":
            Ha_tr, Hb_tr = ma.encode_h1(a_tr, b_tr), mb.encode_h1(a_tr, b_tr)
            Ha_te = ma.encode_h1(a_te, b_te)
            dec = mb.decode_from_h1
        else:
            Ha_tr, Hb_tr = ma.encode(a_tr, b_tr), mb.encode(a_tr, b_tr)
            Ha_te = ma.encode(a_te, b_te)
            dec = mb.decode
    torch.manual_seed(0)
    st = nn.Sequential(nn.Linear(Ha_tr.shape[1], 256), nn.GELU(), nn.Linear(256, Hb_tr.shape[1]))
    opt = torch.optim.Adam(st.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(); F.mse_loss(st(Ha_tr), Hb_tr).backward(); opt.step()
    with torch.no_grad():
        return float((dec(st(Ha_te)).argmax(-1) == y_te).float().mean().item())


def audit_interleaved(model: InterleavedNormModel, ref: ExoticModArithModel, data) -> dict:
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    a_g = torch.arange(59).repeat_interleave(59)
    b_g = torch.arange(59).repeat(59)
    y_g = (a_g + b_g) % 59

    model.eval()
    with torch.no_grad():
        E = model.embed_tokens()
        tr_acc = (model(a_tr, b_tr).argmax(-1) == y_tr).float().mean().item()
        te_acc = (model(a_te, b_te).argmax(-1) == y_te).float().mean().item()

        # 1. Causal ablation: zero-out EVEN (Mexican-Hat) vs ODD (L2) coordinates in E, H1, H2!
        E_no_even = E.clone(); E_no_even[:, 0::2] = 0.0
        E_no_odd  = E.clone(); E_no_odd[:, 1::2]  = 0.0
        acc_e_no_even = (model.decode_from_h1(model.encode_h1_from_embeddings(E_no_even[a_te], E_no_even[b_te])).argmax(-1) == y_te).float().mean().item()
        acc_e_no_odd  = (model.decode_from_h1(model.encode_h1_from_embeddings(E_no_odd[a_te], E_no_odd[b_te])).argmax(-1) == y_te).float().mean().item()

        h1_te = model.encode_h1(a_te, b_te)
        h1_no_even = h1_te.clone(); h1_no_even[:, 0::2] = 0.0
        h1_no_odd  = h1_te.clone(); h1_no_odd[:, 1::2]  = 0.0
        acc_h1_no_even = (model.decode_from_h1(h1_no_even).argmax(-1) == y_te).float().mean().item()
        acc_h1_no_odd  = (model.decode_from_h1(h1_no_odd).argmax(-1) == y_te).float().mean().item()

        h2_te = model.encode(a_te, b_te)
        h2_no_even = h2_te.clone(); h2_no_even[:, 0::2] = 0.0
        h2_no_odd  = h2_te.clone(); h2_no_odd[:, 1::2]  = 0.0
        acc_h2_no_even = (model.decode(h2_no_even).argmax(-1) == y_te).float().mean().item()
        acc_h2_no_odd  = (model.decode(h2_no_odd).argmax(-1) == y_te).float().mean().item()

        # 2. Signal energy entering fc1 from even vs odd embedding dims (and head from even vs odd H2 dims)
        Wa, Wb = model.fc1.weight[:, :32], model.fc1.weight[:, 32:]
        en_e_even = float((E[:, 0::2] @ Wa[:, 0::2].T).pow(2).sum() + (E[:, 0::2] @ Wb[:, 0::2].T).pow(2).sum())
        en_e_odd  = float((E[:, 1::2] @ Wa[:, 1::2].T).pow(2).sum() + (E[:, 1::2] @ Wb[:, 1::2].T).pow(2).sum())
        e_even_share = en_e_even / (en_e_even + en_e_odd + 1e-12)

        Wh = model.head.weight
        en_h2_even = float((h2_te[:, 0::2] @ Wh[:, 0::2].T).pow(2).sum())
        en_h2_odd  = float((h2_te[:, 1::2] @ Wh[:, 1::2].T).pow(2).sum())
        h2_even_share = en_h2_even / (en_h2_even + en_h2_odd + 1e-12)

        # 3. Check Mexican-Hat constraint satisfaction on even indices
        if model.mode == "coord_interleaved_pair":
            pd = torch.cdist(E[:, 0::2], E[:, 0::2]).numpy()
            off = pd[~np.eye(59, dtype=bool)]
            mex_stat = f"E_even pair_dist={off.mean():.2f}±{off.std():.2f}, H2_even rms={h2_te[:,0::2].pow(2).mean(-1).sqrt().mean():.2f}"
        elif model.mode == "coord_interleaved_well":
            e_abs = E[:, 0::2].abs().numpy()
            h_abs = h2_te[:, 0::2].abs().numpy()
            mex_stat = f"E_even |x|={e_abs.mean():.2f}±{e_abs.std():.2f}, H2_even |x|={h_abs.mean():.2f}±{h_abs.std():.2f}"
        else:
            pd = torch.cdist(E[0::2], E[0::2]).numpy()
            off = pd[~np.eye(30, dtype=bool)]
            # Also check accuracy split by (even+even), (even+odd), (odd+odd)!
            preds_te = model(a_te, b_te).argmax(-1)
            ee = ((a_te % 2 == 0) & (b_te % 2 == 0))
            oo = ((a_te % 2 == 1) & (b_te % 2 == 1))
            eo = ~(ee | oo)
            mex_stat = (
                f"even_tok pair_dist={off.mean():.2f}±{off.std():.2f} | "
                f"acc(E+E)={(preds_te[ee]==y_te[ee]).float().mean()*100:.1f}% "
                f"acc(E+O)={(preds_te[eo]==y_te[eo]).float().mean()*100:.1f}% "
                f"acc(O+O)={(preds_te[oo]==y_te[oo]).float().mean()*100:.1f}%"
            )

        # 4. 2D FFT on H1 (full, even-only, odd-only) & layer linearization
        x_g = torch.cat([E[a_g], E[b_g]], dim=-1)
        z1 = model.norm1(model.fc1(x_g)); h1_g = F.gelu(z1)
        z2 = model.norm2(model.fc2(h1_g)); h2_g = F.gelu(z2)

        def fft2_pct(H_t):
            H = H_t.numpy().reshape(59, 59, -1).astype(np.float64)
            Hc = H - H.mean((0, 1), keepdims=True)
            pw = np.sum(np.abs(np.fft.fft2(Hc, axes=(0, 1)))**2, axis=2); pw[0, 0] = 0
            wa, wb = np.arange(59)[:, None], np.arange(59)[None, :]
            m_ax = ((wa == 0) | (wb == 0)) & ~((wa == 0) & (wb == 0))
            m_sum = (wa == wb) & ~m_ax & ~((wa == 0) & (wb == 0))
            m_diff = ((wa + wb) % 59 == 0) & ~m_ax & ~m_sum & ~((wa == 0) & (wb == 0))
            tot = pw.sum() + 1e-12
            return round(pw[m_ax].sum()/tot*100, 1), round(pw[m_sum].sum()/tot*100, 1), round(pw[m_diff].sum()/tot*100, 1)

        h1_fft_ev = fft2_pct(h1_g[:, 0::2])
        h1_fft_od = fft2_pct(h1_g[:, 1::2])
        h2_fft_ev = fft2_pct(h2_g[:, 0::2])
        h2_fft_od = fft2_pct(h2_g[:, 1::2])

        h1_lin = linearize(z1, h1_g)
        acc_lin1 = (model.decode_from_h1(h1_lin).argmax(-1) == y_g).float().mean().item() * 100
        h2_lin = linearize(z2, h2_g)
        acc_lin2 = (model.decode(h2_lin).argmax(-1) == y_g).float().mean().item() * 100

    # 5. Stitching vs l2_baseline
    h1_sq = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h1")["acc"]
    h1_w  = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h1")["acc"]
    h1_mlp = mlp_stitch(model, ref, data, layer="h1")
    h2_sq = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="orth_scale", layer="h2")["acc"]
    h2_w  = stitch_hidden(model, ref, a_tr, b_tr, a_te, b_te, y_te, method="linear", layer="h2")["acc"]
    h2_mlp = mlp_stitch(model, ref, data, layer="h2")

    return {
        "mode": model.mode, "train_acc": tr_acc, "test_acc": te_acc,
        "e_eff_rank": geometry_summary(E)["eff_rank"],
        "h2_eff_rank": geometry_summary(h2_te)["eff_rank"],
        "mex_stat": mex_stat,
        "even_signal_share": {"E_into_fc1": round(e_even_share*100, 1), "H2_into_head": round(h2_even_share*100, 1)},
        "ablate_drop_even_acc": {"E": round(acc_e_no_even*100, 1), "H1": round(acc_h1_no_even*100, 1), "H2": round(acc_h2_no_even*100, 1)},
        "ablate_drop_odd_acc":  {"E": round(acc_e_no_odd*100, 1),  "H1": round(acc_h1_no_odd*100, 1),  "H2": round(acc_h2_no_odd*100, 1)},
        "fft_axes_diag_diff": {"H1_even": h1_fft_ev, "H1_odd": h1_fft_od, "H2_even": h2_fft_ev, "H2_odd": h2_fft_od},
        "causal_linearize": {"Lin1": round(acc_lin1, 1), "Lin2": round(acc_lin2, 1)},
        "stitch_vs_l2": {
            "h1_sq": round(h1_sq*100, 1), "h1_w": round(h1_w*100, 1), "h1_mlp": round(h1_mlp*100, 1),
            "h2_sq": round(h2_sq*100, 1), "h2_w": round(h2_w*100, 1), "h2_mlp": round(h2_mlp*100, 1),
        },
    }


def main():
    os.makedirs("results/checkpoints_interleaved", exist_ok=True)
    data = make_dataset(59)
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data

    ref = ExoticModArithModel("l2_baseline", mod=59)
    ref.load_state_dict(torch.load("results/checkpoints_exotic_mod59/l2_baseline.pt", map_location="cpu", weights_only=True))
    ref.eval()

    modes = ["coord_interleaved_pair", "coord_interleaved_well", "token_interleaved"]
    all_res = {}

    for i, mode in enumerate(modes):
        torch.manual_seed(i); np.random.seed(i)
        m = InterleavedNormModel(mode, mod=59, d_emb=32, d_hid=256)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        t0 = time.time()
        for step in range(1, 4501):
            m.train(); opt.zero_grad()
            ce, reg, _ = compute_interleaved_loss(m, a_tr, b_tr, y_tr)
            (ce + reg).backward(); opt.step()
        elapsed = time.time() - t0
        torch.save(m.state_dict(), f"results/checkpoints_interleaved/{mode}.pt")

        res = audit_interleaved(m, ref, data)
        res["elapsed_s"] = round(elapsed, 1)
        all_res[mode] = res

        print(f"\n=== {mode} (tr={res['train_acc']*100:.1f}%, te={res['test_acc']*100:.1f}%, {elapsed:.1f}s) ===")
        print(f"  Geometry  : E_r={res['e_eff_rank']:.1f}, H2_r={res['h2_eff_rank']:.1f} | {res['mex_stat']}")
        print(f"  Even share: E->fc1={res['even_signal_share']['E_into_fc1']}%, H2->head={res['even_signal_share']['H2_into_head']}%")
        print(f"  Ablate EVEN (keep odd L2 only)  -> E:{res['ablate_drop_even_acc']['E']}% | H1:{res['ablate_drop_even_acc']['H1']}% | H2:{res['ablate_drop_even_acc']['H2']}%")
        print(f"  Ablate ODD  (keep even Mex only)-> E:{res['ablate_drop_odd_acc']['E']}% | H1:{res['ablate_drop_odd_acc']['H1']}% | H2:{res['ablate_drop_odd_acc']['H2']}%")
        print(f"  FFT (ax,dg,df): H1_ev={res['fft_axes_diag_diff']['H1_even']} H1_od={res['fft_axes_diag_diff']['H1_odd']} | H2_ev={res['fft_axes_diag_diff']['H2_even']} H2_od={res['fft_axes_diag_diff']['H2_odd']}")
        print(f"  Linearize : Lin1={res['causal_linearize']['Lin1']}% | Lin2={res['causal_linearize']['Lin2']}%")
        st = res["stitch_vs_l2"]
        print(f"  Stitch->L2: H1(sQ/W/MLP)={st['h1_sq']}/{st['h1_w']}/{st['h1_mlp']}% | H2(sQ/W/MLP)={st['h2_sq']}/{st['h2_w']}/{st['h2_mlp']}%")

    with open("results/interleaved_norms.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved -> results/interleaved_norms.json")


if __name__ == "__main__":
    main()
