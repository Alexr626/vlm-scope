"""Subspace geometry, spectral dimensionality, Fisher discriminant, and cosine matrices."""

from __future__ import annotations

import numpy as np


def effective_rank(
    matrix: np.ndarray,
    tau: float = 0.9,
    *,
    center: bool = True,
) -> int:
    """Minimum number of singular values explaining ``>= tau`` of total variance."""
    if not (0.0 < tau <= 1.0):
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.size == 0:
        return 0
    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    _, sigmas, _ = np.linalg.svd(arr, full_matrices=False)
    energy = np.cumsum(sigmas**2)
    total = float(energy[-1])
    if total < 1e-12:
        return 0
    k = int(np.searchsorted(energy / total, tau)) + 1
    return min(k, len(sigmas))


def extract_subspace(
    matrix: np.ndarray,
    k: int,
    *,
    center: bool = True,
) -> np.ndarray:
    """Extract an orthonormal ``(k, d)`` basis of the top-``k`` right singular vectors."""
    arr = np.asarray(matrix, dtype=np.float64)
    if center:
        arr = arr - arr.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(arr, full_matrices=False)
    return Vt[:k]


def principal_angles(V1: np.ndarray, V2: np.ndarray) -> np.ndarray:
    """Compute principal angles (radians in ``[0, pi/2]``) between orthonormal bases."""
    a = np.asarray(V1, dtype=np.float64)
    b = np.asarray(V2, dtype=np.float64)
    _, sigmas, _ = np.linalg.svd(a @ b.T, full_matrices=False)
    return np.arccos(np.clip(sigmas, 0.0, 1.0))


def subspace_overlap(V1: np.ndarray, V2: np.ndarray) -> float:
    """Mean cosine of principal angles between two subspaces (``1.0`` identical, ``0.0`` orthogonal)."""
    return float(np.mean(np.cos(principal_angles(V1, V2))))


def compute_fdr(
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    pca_dim: int | None = None,
    epsilon: float = 1e-6,
) -> float:
    """Compute Fisher Discriminant Ratio ``(mu_a - mu_b)^T (Sigma_a + Sigma_b + eps I)^{-1} (mu_a - mu_b)``."""
    a = np.asarray(X_a, dtype=np.float64)
    b = np.asarray(X_b, dtype=np.float64)
    if len(a) < 2 or len(b) < 2:
        return float("nan")

    if pca_dim is None:
        n_min = min(len(a), len(b))
        if n_min < a.shape[1]:
            pca_dim = max(1, n_min - 1)

    if pca_dim is not None:
        from sklearn.decomposition import PCA

        stacked = np.vstack([a, b])
        n_comp = min(pca_dim, stacked.shape[0] - 1, stacked.shape[1])
        if n_comp < 1:
            return float("nan")
        pca = PCA(n_components=n_comp)
        pca.fit(stacked)
        a = pca.transform(a)
        b = pca.transform(b)

    d = a.shape[1]
    mu_a = a.mean(axis=0)
    mu_b = b.mean(axis=0)
    sigma_a = np.cov(a.T) if len(a) > 1 else np.zeros((d, d))
    sigma_b = np.cov(b.T) if len(b) > 1 else np.zeros((d, d))
    if d == 1:
        sigma_a = np.array([[float(sigma_a)]])
        sigma_b = np.array([[float(sigma_b)]])

    diff = mu_a - mu_b
    sigma_sum = sigma_a + sigma_b + epsilon * np.eye(d)
    try:
        return float(diff @ np.linalg.solve(sigma_sum, diff))
    except np.linalg.LinAlgError:
        return float("nan")


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for an ``(N, D)`` array of row vectors."""
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {mat.shape}.")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    unit = mat / safe_norms
    sim = unit @ unit.T
    zero_mask = (norms[:, 0] <= 1e-12)
    if np.any(zero_mask):
        sim[zero_mask, :] = float("nan")
        sim[:, zero_mask] = float("nan")
    return sim
