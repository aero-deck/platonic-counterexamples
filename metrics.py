"""Representation alignment, geometry diagnostics, and model stitching utilities.

Tests whether two representations X and Y can be intermixed up to isotropic
scaling and orthogonal rotation (Y ~ s * (X - mu_X) @ Q + mu_Y), vs. general
linear maps (Y ~ X @ W + b), and modulo group automorphisms of Z_n.
"""

from __future__ import annotations

import math
import numpy as np
import torch


def _to_np(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def linear_cka(X: np.ndarray | torch.Tensor, Y: np.ndarray | torch.Tensor) -> float:
    """Linear Centered Kernel Alignment (invariant to isotropic scaling & orthogonal maps)."""
    X = _to_np(X)
    Y = _to_np(Y)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Use O(N * d^2) form instead of O(N^2) Gram matrix for scalability
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = np.sum(XtY * XtY)
    den = math.sqrt(max(np.sum(XtX * XtX) * np.sum(YtY * YtY), 1e-30))
    return float(num / den)


def fit_orthogonal_scaling(
    X: np.ndarray | torch.Tensor,
    Y: np.ndarray | torch.Tensor,
) -> dict:
    """Exact Procrustes alignment with centering + isotropic scaling:
        T(x) = s * (x - mu_X) @ Q + mu_Y,   Q^T Q = I, s >= 0.
    Supports d_X != d_Y via zero-padding.
    """
    X = _to_np(X)
    Y = _to_np(Y)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y

    dx, dy = Xc.shape[1], Yc.shape[1]
    d = max(dx, dy)
    if dx < d:
        Xc_pad = np.pad(Xc, ((0, 0), (0, d - dx)))
    else:
        Xc_pad = Xc
    if dy < d:
        Yc_pad = np.pad(Yc, ((0, 0), (0, d - dy)))
    else:
        Yc_pad = Yc

    M = Xc_pad.T @ Yc_pad
    U, S, Vt = np.linalg.svd(M, full_matrices=True)
    Q = U @ Vt
    denom = float(np.sum(Xc_pad * Xc_pad))
    s = float(np.sum(S) / max(denom, 1e-12))

    return {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "Q": Q,
        "s": s,
        "dx": dx,
        "dy": dy,
    }


def apply_orthogonal_scaling(X: np.ndarray | torch.Tensor, params: dict) -> np.ndarray:
    X = _to_np(X)
    Xc = X - params["mu_x"]
    d = params["Q"].shape[0]
    if Xc.shape[1] < d:
        Xc = np.pad(Xc, ((0, 0), (0, d - Xc.shape[1])))
    pred = params["s"] * (Xc @ params["Q"])
    pred = pred[:, : params["dy"]] + params["mu_y"]
    return pred


def fit_ridge_linear(
    X: np.ndarray | torch.Tensor,
    Y: np.ndarray | torch.Tensor,
    alpha: float = 1e-3,
) -> dict:
    """General affine map T(x) = (x - mu_X) @ W + mu_Y (allows arbitrary shearing/scaling)."""
    X = _to_np(X)
    Y = _to_np(Y)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    d = Xc.shape[1]
    A = Xc.T @ Xc + alpha * np.eye(d)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return {"mu_x": mu_x, "mu_y": mu_y, "W": W}


def apply_ridge_linear(X: np.ndarray | torch.Tensor, params: dict) -> np.ndarray:
    X = _to_np(X)
    return (X - params["mu_x"]) @ params["W"] + params["mu_y"]


def r2_score(Y_pred: np.ndarray, Y_true: np.ndarray) -> float:
    Y_pred = _to_np(Y_pred)
    Y_true = _to_np(Y_true)
    Yc = Y_true - Y_true.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum(Yc * Yc))
    ss_res = float(np.sum((Y_pred - Y_true) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def procrustes_r2(X: np.ndarray | torch.Tensor, Y: np.ndarray | torch.Tensor) -> float:
    p = fit_orthogonal_scaling(X, Y)
    return r2_score(apply_orthogonal_scaling(X, p), Y)


def linear_r2(X: np.ndarray | torch.Tensor, Y: np.ndarray | torch.Tensor, alpha: float = 1e-3) -> float:
    p = fit_ridge_linear(X, Y, alpha=alpha)
    return r2_score(apply_ridge_linear(X, p), Y)


def group_automorphisms(mod: int) -> list[int]:
    """Return all units c in Z_mod^* (i.e., gcd(c, mod) == 1)."""
    return [c for c in range(1, mod) if math.gcd(c, mod) == 1]


def automorphism_max_embedding_alignment(
    E1: np.ndarray | torch.Tensor,
    E2: np.ndarray | torch.Tensor,
    mod: int,
) -> dict:
    """Maximize CKA and Procrustes R^2 over all group automorphisms a -> (c*a + shift) mod n.

    Checks both raw alignment (c=1, shift=0) and best automorphism (c in Z_n^*).
    Note: for modular addition, E(a) and E(c*a mod n) represent the exact same
    group up to input relabeling. If alignment is STILL low after maximizing over
    all c in Z_n^*, the counterexample cannot be dismissed as frequency-choice symmetry.
    """
    E1 = _to_np(E1)
    E2 = _to_np(E2)
    raw_cka = linear_cka(E1, E2)
    raw_proc_r2 = procrustes_r2(E1, E2)
    raw_lin_r2 = linear_r2(E1, E2)

    best_cka = -1.0
    best_c_cka = 1
    best_proc_r2 = -1e9
    best_c_proc = 1
    best_lin_r2 = -1e9

    idx_base = np.arange(mod)
    for c in group_automorphisms(mod):
        perm = (c * idx_base) % mod
        E1p = E1[perm]
        cka_val = linear_cka(E1p, E2)
        if cka_val > best_cka:
            best_cka = cka_val
            best_c_cka = c
        pr2 = procrustes_r2(E1p, E2)
        if pr2 > best_proc_r2:
            best_proc_r2 = pr2
            best_c_proc = c
        lr2 = linear_r2(E1p, E2)
        if lr2 > best_lin_r2:
            best_lin_r2 = lr2

    return {
        "raw_cka": raw_cka,
        "raw_procrustes_r2": raw_proc_r2,
        "raw_linear_r2": raw_lin_r2,
        "aut_max_cka": best_cka,
        "aut_best_c_cka": best_c_cka,
        "aut_max_procrustes_r2": best_proc_r2,
        "aut_best_c_proc": best_c_proc,
        "aut_max_linear_r2": best_lin_r2,
    }


def geometry_summary(X: np.ndarray | torch.Tensor) -> dict:
    """Intrinsic geometric & spectral diagnostics of a representation matrix X (N, d)."""
    X = _to_np(X)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, _ = np.linalg.svd(Xc, full_matrices=False)
    energy = S ** 2
    total_e = float(np.sum(energy)) + 1e-12
    p_e = energy / total_e
    # Spectral entropy effective rank (Roy & Vetterli)
    p_sv = S / (float(np.sum(S)) + 1e-12)
    eff_rank = float(np.exp(-np.sum(p_sv * np.log(p_sv + 1e-12))))
    cum_e = np.cumsum(p_e)
    rank_95 = int(np.searchsorted(cum_e, 0.95) + 1)
    rank_99 = int(np.searchsorted(cum_e, 0.99) + 1)

    # Coordinate kurtosis / hypercube-ness vs sparsity
    # For uniform {-1, +1} hypercube: ||x||_1 / (sqrt(d) ||x||_2) == 1.0
    # For sparse 1-hot / L1 polytope: ||x||_1 / (sqrt(d) ||x||_2) == 1/sqrt(d)
    l2_norms = np.linalg.norm(X, axis=1) + 1e-12
    l1_norms = np.sum(np.abs(X), axis=1)
    linf_norms = np.max(np.abs(X), axis=1)
    d = X.shape[1]
    l1_over_l2_norm = float(np.mean(l1_norms / (math.sqrt(d) * l2_norms)))
    linf_over_l2_norm = float(np.mean(linf_norms / l2_norms))
    radial_cv = float(np.std(l2_norms) / (np.mean(l2_norms) + 1e-12))

    # Circularity check (for token embeddings of shape (n, d)):
    # ratio of distance(0, n-1) to mean adjacent distance(a, a+1)
    n = X.shape[0]
    adj_dists = np.linalg.norm(X[1:] - X[:-1], axis=1)
    wrap_dist = float(np.linalg.norm(X[0] - X[-1]))
    wrap_ratio = float(wrap_dist / (float(np.mean(adj_dists)) + 1e-12))

    return {
        "eff_rank": eff_rank,
        "rank_95": rank_95,
        "rank_99": rank_99,
        "top5_sv_frac": [float(v) for v in (S[:5] / (S[0] + 1e-12))],
        "l1_over_sqrt_d_l2": l1_over_l2_norm,
        "linf_over_l2": linf_over_l2_norm,
        "radial_cv": radial_cv,
        "wrap_to_adj_ratio": wrap_ratio,
    }


@torch.no_grad()
def stitch_embeddings(
    model_a,
    model_b,
    a_test: torch.Tensor,
    b_test: torch.Tensor,
    y_test: torch.Tensor,
    mod: int,
    method: str = "orth_scale",
    allow_automorphism: bool = False,
) -> float:
    """Intermix model_a's token embeddings into model_b's encoder+decoder via T(E_A).

    If allow_automorphism=True, finds the best group automorphism c in Z_mod^*
    aligning E_A[c*x mod n] -> E_B[x] and evaluates accuracy accordingly.
    """
    device = next(model_b.parameters()).device
    Ea = _to_np(model_a.embed_tokens())
    Eb = _to_np(model_b.embed_tokens())

    c_list = group_automorphisms(mod) if allow_automorphism else [1]
    best_c = 1
    best_r2 = -1e9
    best_params = None
    idx_base = np.arange(mod)

    for c in c_list:
        Ea_perm = Ea[(c * idx_base) % mod]
        if method == "orth_scale":
            params = fit_orthogonal_scaling(Ea_perm, Eb)
            pred = apply_orthogonal_scaling(Ea_perm, params)
        elif method == "linear":
            params = fit_ridge_linear(Ea_perm, Eb)
            pred = apply_ridge_linear(Ea_perm, params)
        else:
            raise ValueError(f"Unknown method: {method}")
        score = r2_score(pred, Eb)
        if score > best_r2:
            best_r2 = score
            best_c = c
            best_params = params

    Ea_perm = Ea[(best_c * idx_base) % mod]
    if method == "orth_scale":
        E_stitched_np = apply_orthogonal_scaling(Ea_perm, best_params)
    else:
        E_stitched_np = apply_ridge_linear(Ea_perm, best_params)

    E_stitched = torch.tensor(E_stitched_np, dtype=torch.float32, device=device)
    # Note: because Ea_perm[x] = Ea[best_c * x], feeding E_stitched[a_test], E_stitched[b_test]
    # into model_b directly predicts (a_test + b_test) mod n!
    h = model_b.encode_from_embeddings(E_stitched[a_test], E_stitched[b_test])
    logits = model_b.decode(h)
    acc = (logits.argmax(dim=-1) == y_test).float().mean().item()
    return float(acc)


@torch.no_grad()
def stitch_hidden(
    model_a,
    model_b,
    a_train: torch.Tensor,
    b_train: torch.Tensor,
    a_test: torch.Tensor,
    b_test: torch.Tensor,
    y_test: torch.Tensor,
    method: str = "orth_scale",
    layer: str = "h2",
) -> dict:
    """Intermix model_a's hidden representations (h1 or h2) into model_b's downstream layers via T(H_A).

    Fits T on the training pairs, evaluates stitched accuracy + R^2 on held-out test pairs.
    """
    device = next(model_b.parameters()).device
    if layer == "h2":
        enc_a = model_a.encode
        enc_b = model_b.encode
        dec_b = model_b.decode
    elif layer == "h1":
        enc_a = model_a.encode_h1
        enc_b = model_b.encode_h1
        dec_b = model_b.decode_from_h1
    else:
        raise ValueError(f"Unknown layer: {layer}")

    Ha_tr = _to_np(enc_a(a_train, b_train))
    Hb_tr = _to_np(enc_b(a_train, b_train))
    Ha_te = _to_np(enc_a(a_test, b_test))
    Hb_te = _to_np(enc_b(a_test, b_test))

    if method == "orth_scale":
        params = fit_orthogonal_scaling(Ha_tr, Hb_tr)
        H_stitched_np = apply_orthogonal_scaling(Ha_te, params)
    elif method == "linear":
        params = fit_ridge_linear(Ha_tr, Hb_tr, alpha=1e-2)
        H_stitched_np = apply_ridge_linear(Ha_te, params)
    else:
        raise ValueError(f"Unknown method: {method}")

    test_r2 = r2_score(H_stitched_np, Hb_te)
    H_stitched = torch.tensor(H_stitched_np, dtype=torch.float32, device=device)
    logits = dec_b(H_stitched)
    acc = (logits.argmax(dim=-1) == y_test).float().mean().item()
    return {"acc": float(acc), "test_r2": float(test_r2)}
