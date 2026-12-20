"""Fact-memorization stress test: l2_dot vs euclidean_proto vs hyperbolic_poincare.

Tests whether bounded nearest-prototype distance (which crushes algorithmic grokking)
actually has a harder time memorizing unstructured random facts (zero algebraic rule):
  1. (entity, relation) -> random value  (1,024 facts, 64 entities x 16 relations -> 64 classes)
  2. High-load random pair table         (2,500 random (a, b) -> random class in 0..58)
Each tested BOTH with standard weight decay (matching grokking runs) AND zero weight decay (reg=0).
"""

from __future__ import annotations

import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from poincare_acid_test import AcidTestModel


def make_entity_relation_facts(n_ent: int = 64, n_rel: int = 16, n_val: int = 64, seed: int = 42):
    """Pure unstructured knowledge base: 1,024 random (entity, relation) -> value facts."""
    g = torch.Generator().manual_seed(seed)
    a = torch.arange(n_ent).repeat_interleave(n_rel)
    b = torch.arange(n_rel).repeat(n_ent) + n_ent  # disjoint token IDs for relations
    y = torch.randint(0, n_val, (n_ent * n_rel,), generator=g)
    return a, b, y, n_ent + n_rel, n_val


def make_random_pair_facts(n_tok: int = 59, n_facts: int = 2500, n_cls: int = 59, seed: int = 42):
    """High-load unstructured random lookup table of n_facts pairs (a, b) -> random class."""
    g = torch.Generator().manual_seed(seed)
    a_all = torch.arange(n_tok).repeat_interleave(n_tok)
    b_all = torch.arange(n_tok).repeat(n_tok)
    perm = torch.randperm(n_tok * n_tok, generator=g)[:n_facts]
    a, b = a_all[perm], b_all[perm]
    y = torch.randint(0, n_cls, (n_facts,), generator=g)
    return a, b, y, n_tok, n_cls


def run_mem(kind: str, a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, n_tok: int, n_cls: int, use_reg: bool, max_steps: int = 1500, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AcidTestModel(kind, n_tok, n_cls, d_emb=32, d_hid=256)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    t0 = time.time()
    s50 = s90 = s99 = s100 = None
    best_acc = 0.0
    final_acc = 0.0
    final_loss = 0.0

    for step in range(1, max_steps + 1):
        model.train()
        opt.zero_grad()
        logits = model(a, b)
        ce = F.cross_entropy(logits, y)
        if use_reg:
            mlp_l2 = sum(p.pow(2).sum() for n, p in model.named_parameters() if not n.startswith("emb.") and p.ndim >= 2)
            reg = 1e-3 * model.emb.weight.pow(2).sum() + 3e-4 * mlp_l2
        else:
            reg = 0.0
        (ce + reg).backward()
        opt.step()

        if step % 25 == 0 or step == max_steps:
            with torch.no_grad():
                acc = (logits.argmax(-1) == y).float().mean().item()
            final_acc = acc
            final_loss = float(ce.item())
            best_acc = max(best_acc, acc)
            if s50 is None and acc >= 0.50:
                s50 = step
            if s90 is None and acc >= 0.90:
                s90 = step
            if s99 is None and acc >= 0.99:
                s99 = step
            if s100 is None and acc >= 0.9999:
                s100 = step
                break

    return {
        "kind": kind, "use_reg": use_reg, "best_acc": best_acc, "final_acc": final_acc,
        "final_ce": final_loss, "s50": s50, "s90": s90, "s99": s99, "s100": s100,
        "elapsed_s": time.time() - t0,
    }


def main():
    os.makedirs("results", exist_ok=True)
    suites = [
        ("entity_rel_1024", make_entity_relation_facts(64, 16, 64), 1500),
        ("random_pairs_2500", make_random_pair_facts(59, 2500, 59), 1500),
    ]
    kinds = ["l2_dot", "euclidean_proto", "hyperbolic_poincare"]
    results = {}

    for name, (a, b, y, n_tok, n_cls), max_steps in suites:
        results[name] = {}
        for use_reg in [True, False]:
            tag = "with_reg" if use_reg else "no_reg"
            print(f"\n=== {name} ({len(y)} random facts, {n_cls} classes, {tag}) ===")
            results[name][tag] = {}
            for kind in kinds:
                r = run_mem(kind, a, b, y, n_tok, n_cls, use_reg=use_reg, max_steps=max_steps, seed=0)
                results[name][tag][kind] = r
                print(
                    f"  {kind:20s} | best={r['best_acc']*100:5.1f}% (CE={r['final_ce']:.3f}) | "
                    f"50%@{str(r['s50']):>4s} 90%@{str(r['s90']):>4s} 99%@{str(r['s99']):>4s} 100%@{str(r['s100']):>4s} ({r['elapsed_s']:.1f}s)"
                )

    with open("results/fact_memorization.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved -> results/fact_memorization.json")


if __name__ == "__main__":
    main()
