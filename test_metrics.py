"""Unit tests verifying invariance properties of alignment metrics."""

import numpy as np
from metrics import (
    linear_cka,
    procrustes_r2,
    linear_r2,
    automorphism_max_embedding_alignment,
    fit_orthogonal_scaling,
    apply_orthogonal_scaling,
)


def test_orthogonal_and_scaling_invariance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(59, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Y = 3.7 * X @ Q + rng.normal(size=(1, 16))

    assert abs(linear_cka(X, Y) - 1.0) < 1e-10
    assert abs(procrustes_r2(X, Y) - 1.0) < 1e-10
    assert abs(linear_r2(X, Y, alpha=1e-10) - 1.0) < 1e-9

    # Non-isotropic scaling breaks Procrustes s*Q and CKA, but passes general linear W
    D = np.diag(np.geomspace(1.0, 100.0, 16))
    Y_aniso = X @ D @ Q
    assert procrustes_r2(X, Y_aniso) < 0.75
    assert linear_cka(X, Y_aniso) < 0.75
    assert linear_r2(X, Y_aniso, alpha=1e-10) > 0.9999


def test_automorphism_invariance_vs_topology_break():
    mod = 59
    a = np.arange(mod)
    # Two circles with different frequencies k=1 and k=17 -> automorphism related!
    E_k1 = np.stack([np.cos(2 * np.pi * a / mod), np.sin(2 * np.pi * a / mod)], axis=1)
    E_k17 = np.stack([np.cos(2 * np.pi * 17 * a / mod), np.sin(2 * np.pi * 17 * a / mod)], axis=1)
    res_circles = automorphism_max_embedding_alignment(E_k1, E_k17, mod)
    assert res_circles["raw_cka"] < 1e-6
    assert abs(res_circles["aut_max_cka"] - 1.0) < 1e-10
    assert abs(res_circles["aut_max_procrustes_r2"] - 1.0) < 1e-10

    # 1D line segment vs 2D circle -> topologically distinct even under ALL automorphisms!
    E_line = np.stack([a / mod, np.zeros_like(a, dtype=float)], axis=1)
    res_line_circle = automorphism_max_embedding_alignment(E_line, E_k1, mod)
    assert res_line_circle["aut_max_cka"] < 0.5
    assert res_line_circle["aut_max_procrustes_r2"] < 0.5


def test_zero_padded_procrustes():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(59, 8))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Y = np.pad(X, ((0, 0), (0, 8))) @ Q * 2.5
    p = fit_orthogonal_scaling(X, Y)
    Y_hat = apply_orthogonal_scaling(X, p)
    assert np.allclose(Y_hat, Y, atol=1e-8)


if __name__ == "__main__":
    test_orthogonal_and_scaling_invariance()
    test_automorphism_invariance_vs_topology_break()
    test_zero_padded_procrustes()
    print("All metric unit tests passed!")
