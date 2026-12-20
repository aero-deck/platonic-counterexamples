# Exotic Norms & Counterexamples to the Platonic Representation Hypothesis

Experimental sandbox and interactive visual field guide testing whether swapping the underlying norm, metric, or geometric potential breaks the **Platonic Representation Hypothesis (PRH)** on modular addition `(a + b) mod 59` and `(a + b) mod 64`.

![Exotic Norms Explainer](docs/assets/explainer.gif)

**[Live Interactive Field Guide](https://aero-deck.github.io/platonic-counterexamples/)**

## Visual Field Guide
Open [`docs/index.html`](docs/index.html) locally (or view via GitHub Pages once enabled) for:
- An **interactive $L_p$-ball explorer** ($p \in [0.4, \infty]$)
- Dedicated sections & custom visualizations for **12 generalizing geometries**:
  - **Classical $L_p$ triad** ($L_1$ cross-polytope, $L_2$ sphere, $L_\infty$ hypercube) + Anisotropic $L_2$ control
  - **Hyperbolic Poincaré Ball ($\mathbb{B}^d$)** — 4D Clifford torus at $r = 0.40$ (`100.0%` acc; breaks `sQ`, `W`, and even nonlinear `MLP` stitching at `1.6%–3%`; exact `Quad₁ + Lin₂` Taylor proof)
  - **Pairwise Ring-Zero / Mexican-Hat Potential** — equidistant token packing (`1.01 ± 0.10`) causing nullspace-decoy padding & a depth-inverted Layer-1 linear bypass (`Linearize GeLU₁ → 98.0%`)
  - **Concentric Orbital Shells** ($\sin^2(\pi\|e\|_2)$) — 100% of tokens quantized onto `r ∈ {3, 4}`
  - **Strictly Valid Convex Norms:** Flat-Torus Polydisk ($L_{\infty,2}$) & Top-$k$ Permutohedron
  - **Axiom-Breaking Norms:** Asymmetric Randers Wind ($\|x\|_2 + v^\top x$) & Non-Convex Astroid ($L_{0.5}$)
  - **Spectral Nuclear Norm ($S_1$)** & Bilinear Clock vs. Pizza 2D-FFT circuitry
  - **2-Adic Ultrametric Tree on `mod 64`** — spontaneous `{1, 2, 4, 8, 16, 32}` dyadic tower with all 5 binary carries decodable in `H1` at `99.3%–100.0%`
- Default-collapsed undergrad-level explainers (`🍼 I'm a baby`) for every section & chart, plus a full technical appendix.

## Quick Reproduction

```bash
pip install torch numpy scipy matplotlib

# 1. Verify alignment & Procrustes invariance unit tests
python test_metrics.py

# 2. Classical norm suite, Nuclear sweep & L_inf tuning
python run_first_pass.py --mod 59 --steps 3500 --device cpu
python run_followups.py --exp nuclear --device cpu
python run_followups.py --exp linf --device cpu

# 3. Full exotic norm suites (11 models on mod 59 + 4 models on mod 64)
python exotic_norms.py --suite mod59
python exotic_norms.py --suite mod64

# 4. Mechanistic circuitry audit, causal dissections & site figures
python circuit_audit.py --mod 59 --device cpu
python dissect_mexican_poincare.py
python generate_site_figures.py
python generate_reworked_figures.py
```
