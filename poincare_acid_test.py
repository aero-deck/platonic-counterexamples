"""Poincare Acid Test: Is hyperbolic geometry genuinely better, or is it prototype readout / task-specific?

Compares 3 apples-to-apples models:
  1. l2_dot             : Standard Euclidean MLP + RMSNorm + dot-product head
  2. euclidean_proto    : CONTROL #0 — identical tanh-bounded ball & prototype readout, flat Euclidean distance
  3. hyperbolic_poincare: Identical tanh-bounded ball & prototype readout, exact Poincare hyperbolic distance

Across 4 benchmarks:
  1. mod59_50 : (a + b) mod 59, 50% train / 50% test  (2 seeds)
  2. mod59_30 : (a + b) mod 59, 30% train / 70% test  (2 seeds — hard low-data grokking)
  3. s5_40    : Non-abelian permutation group S_5 (120 elements), 40% train / 60% test
  4. tree_lca : Binary-tree Lowest Common Ancestor (63 nodes, depth 6), 50% train / 50% test
                + checks whether node depth correlates with embedding radius!
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSL2Norm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class AcidTestModel(nn.Module):
    def __init__(self, kind: str, n_tokens: int, n_classes: int, d_emb: int = 32, d_hid: int = 256):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(n_tokens, d_emb)
        nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d_emb))

        if kind == "l2_dot":
            self.emb_norm = RMSL2Norm(d_emb)
            self.norm1 = RMSL2Norm(d_hid)
            self.norm2 = RMSL2Norm(d_hid)
            self.head = nn.Linear(d_hid, n_classes)
        elif kind in ("euclidean_proto", "hyperbolic_poincare"):
            self.emb_norm = nn.Identity()
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
            self.prototypes = nn.Parameter(torch.randn(n_classes, d_hid) * 0.15)
            self.log_temp = nn.Parameter(torch.tensor(math.log(4.0)))
        else:
            raise ValueError(f"Unknown kind: {kind}")

        self.fc1 = nn.Linear(2 * d_emb, d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)

    def _to_ball(self, x: torch.Tensor, max_norm: float = 0.92) -> torch.Tensor:
        n = torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        return x / n * (max_norm * torch.tanh(n))

    def embed_tokens(self) -> torch.Tensor:
        E = self.emb_norm(self.emb.weight)
        if self.kind in ("euclidean_proto", "hyperbolic_poincare"):
            return self._to_ball(E)
        return E

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        E = self.embed_tokens()
        x = torch.cat([E[a], E[b]], dim=-1)
        h1 = F.gelu(self.norm1(self.fc1(x)))
        h2 = F.gelu(self.norm2(self.fc2(h1)))

        if self.kind == "l2_dot":
            return self.head(h2)

        h = self._to_ball(h2)
        u = self._to_ball(self.prototypes)
        temp = self.log_temp.exp().clamp(0.2, 40.0)

        sq_h = h.pow(2).sum(dim=-1, keepdim=True)
        sq_u = u.pow(2).sum(dim=-1).unsqueeze(0)
        sq_diff = (sq_h + sq_u - 2.0 * (h @ u.T)).clamp(min=1e-7)

        if self.kind == "euclidean_proto":
            dist = torch.sqrt(sq_diff)
            return -temp * dist

        # Exact Poincare hyperbolic distance
        denom = ((1.0 - sq_h) * (1.0 - sq_u)).clamp(min=1e-5)
        arg = (1.0 + 2.0 * sq_diff / denom).clamp(min=1.0 + 1e-6)
        dist = torch.acosh(arg)
        return -temp * dist


# ---------------------------------------------------------------------------
# Benchmark Dataset Generators
# ---------------------------------------------------------------------------

def make_mod_add(mod: int, train_frac: float, split_seed: int = 42):
    a = torch.arange(mod).repeat_interleave(mod)
    b = torch.arange(mod).repeat(mod)
    y = (a + b) % mod
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(y), generator=g)
    n_tr = int(len(y) * train_frac)
    tr, te = perm[:n_tr], perm[n_tr:]
    return (a[tr], b[tr], y[tr], a[te], b[te], y[te]), mod, mod, None


def make_s5_composition(train_frac: float = 0.4, split_seed: int = 42):
    """Non-abelian symmetric group S_5 (120 permutations): (sigma, tau) -> sigma o tau."""
    perms = list(itertools.permutations(range(5)))
    idx_map = {p: i for i, p in enumerate(perms)}
    n = len(perms)  # 120
    a_list, b_list, y_list = [], [], []
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            comp = tuple(p[q[k]] for k in range(5))
            a_list.append(i)
            b_list.append(j)
            y_list.append(idx_map[comp])
    a = torch.tensor(a_list, dtype=torch.long)
    b = torch.tensor(b_list, dtype=torch.long)
    y = torch.tensor(y_list, dtype=torch.long)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(y), generator=g)
    n_tr = int(len(y) * train_frac)
    tr, te = perm[:n_tr], perm[n_tr:]
    return (a[tr], b[tr], y[tr], a[te], b[te], y[te]), n, n, None


def make_tree_lca(depth: int = 6, train_frac: float = 0.5, split_seed: int = 42):
    """Complete binary tree of `depth` levels (n = 2^depth - 1 = 63 nodes, 1-indexed internally).
    Predict Lowest Common Ancestor LCA(u, v) for all (u, v) pairs.
    """
    n = (1 << depth) - 1  # 63
    # 1-indexed node IDs: 1 is root (depth 0), children of k are 2k, 2k+1
    node_depths = np.array([int(math.floor(math.log2(i))) for i in range(1, n + 1)], dtype=np.float64)

    def lca(u1: int, v1: int) -> int:
        while u1 != v1:
            if u1 > v1:
                u1 //= 2
            else:
                v1 //= 2
        return u1 - 1  # back to 0-indexed

    a_list, b_list, y_list = [], [], []
    for u in range(n):
        for v in range(n):
            a_list.append(u)
            b_list.append(v)
            y_list.append(lca(u + 1, v + 1))
    a = torch.tensor(a_list, dtype=torch.long)
    b = torch.tensor(b_list, dtype=torch.long)
    y = torch.tensor(y_list, dtype=torch.long)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(y), generator=g)
    n_tr = int(len(y) * train_frac)
    tr, te = perm[:n_tr], perm[n_tr:]
    return (a[tr], b[tr], y[tr], a[te], b[te], y[te]), n, n, {"node_depths": node_depths}


def run_one(kind: str, data, n_tok: int, n_cls: int, max_steps: int, lr: float, seed: int, batch_size: int | None = None, meta: dict | None = None) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    a_tr, b_tr, y_tr, a_te, b_te, y_te = data
    model = AcidTestModel(kind, n_tok, n_cls, d_emb=32, d_hid=256)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.time()
    step_tr99 = step_te50 = step_te95 = step_te99 = None
    best_te = 0.0
    final_tr = final_te = 0.0
    n_tr = len(y_tr)

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        if batch_size is not None and batch_size < n_tr:
            idx = torch.randint(0, n_tr, (batch_size,))
            logits = model(a_tr[idx], b_tr[idx])
            ce = F.cross_entropy(logits, y_tr[idx])
        else:
            logits = model(a_tr, b_tr)
            ce = F.cross_entropy(logits, y_tr)

        mlp_l2 = sum(p.pow(2).sum() for n, p in model.named_parameters() if not n.startswith("emb.") and p.ndim >= 2)
        reg = 1e-3 * model.emb.weight.pow(2).sum() + 3e-4 * mlp_l2
        (ce + reg).backward()
        opt.step()

        if step % 50 == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                tr_acc = (model(a_tr, b_tr).argmax(-1) == y_tr).float().mean().item()
                te_acc = (model(a_te, b_te).argmax(-1) == y_te).float().mean().item()
            final_tr, final_te = tr_acc, te_acc
            best_te = max(best_te, te_acc)
            if step_tr99 is None and tr_acc >= 0.99:
                step_tr99 = step
            if step_te50 is None and te_acc >= 0.50:
                step_te50 = step
            if step_te95 is None and te_acc >= 0.95:
                step_te95 = step
            if step_te99 is None and te_acc >= 0.99:
                step_te99 = step
            if te_acc >= 0.999:
                break

    elapsed = time.time() - t0
    extra = {}
    if meta is not None and "node_depths" in meta:
        with torch.no_grad():
            E = model.embed_tokens().numpy()
            radii = np.linalg.norm(E, axis=-1)
            r_corr = float(np.corrcoef(radii, meta["node_depths"])[0, 1])
            extra["depth_radius_corr"] = r_corr
            extra["root_radius"] = float(radii[0])
            extra["leaf_mean_radius"] = float(radii[31:].mean())

    return {
        "kind": kind, "seed": seed, "final_tr": final_tr, "final_te": final_te, "best_te": best_te,
        "step_tr99": step_tr99, "step_te50": step_te50, "step_te95": step_te95, "step_te99": step_te99,
        "elapsed_s": elapsed, "extra": extra,
    }


def main():
    os.makedirs("results", exist_ok=True)
    benchmarks = [
        ("mod59_50pct", make_mod_add(59, 0.50), 3000, 3e-3, [0, 1], None),
        ("mod59_30pct", make_mod_add(59, 0.30), 4500, 3e-3, [0, 1], None),
        ("s5_40pct",    make_s5_composition(0.40), 2500, 3e-3, [0], 1024),
        ("tree_lca_63", make_tree_lca(6, 0.50), 3000, 3e-3, [0, 1], None),
    ]
    kinds = ["l2_dot", "euclidean_proto", "hyperbolic_poincare"]
    all_res = {}

    for bname, (data, n_tok, n_cls, meta), max_steps, lr, seeds, bs in benchmarks:
        print(f"\n================ {bname} (n_tok={n_tok}, n_tr={len(data[2])}, n_te={len(data[5])}) ================")
        all_res[bname] = {}
        for kind in kinds:
            runs = []
            for seed in seeds:
                r = run_one(kind, data, n_tok, n_cls, max_steps, lr, seed, batch_size=bs, meta=meta)
                runs.append(r)
                ex_s = ""
                if "depth_radius_corr" in r["extra"]:
                    ex_s = f" | depth-r corr={r['extra']['depth_radius_corr']:+.2f} (root={r['extra']['root_radius']:.2f}, leaf={r['extra']['leaf_mean_radius']:.2f})"
                print(
                    f"  {kind:20s} s={seed} | best_te={r['best_te']*100:5.1f}% | "
                    f"tr99@{str(r['step_tr99']):>4s} te50@{str(r['step_te50']):>4s} "
                    f"te95@{str(r['step_te95']):>4s} te99@{str(r['step_te99']):>4s} ({r['elapsed_s']:.1f}s){ex_s}"
                )
            all_res[bname][kind] = runs

    with open("results/poincare_acid_test.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved -> results/poincare_acid_test.json")


if __name__ == "__main__":
    main()
