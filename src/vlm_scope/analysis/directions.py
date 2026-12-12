"""Contrastive direction estimators and paired-sample alignment helpers."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence

import numpy as np


def _orient_sign(v: np.ndarray, ref_diff: np.ndarray) -> np.ndarray:
    """Orient unit vector ``v`` so ``dot(v, ref_diff) >= 0``."""
    if float(np.dot(v, ref_diff)) < 0.0:
        return -v
    return v


def mean_diff_direction(
    H_pos: np.ndarray,
    H_neg: np.ndarray,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Difference-in-means direction ``mu_pos - mu_neg`` (optionally unit-normalized)."""
    pos = np.asarray(H_pos, dtype=np.float64)
    neg = np.asarray(H_neg, dtype=np.float64)
    diff = pos.mean(axis=0) - neg.mean(axis=0)
    if normalize:
        norm = float(np.linalg.norm(diff))
        if norm < 1e-12:
            raise ValueError("Mean difference vector has near-zero norm.")
        diff = diff / norm
    return diff


def joint_pca_direction(H_pos: np.ndarray, H_neg: np.ndarray) -> np.ndarray:
    """Top-1 PC of the midpoint-centered stacked activation matrix ``[H_pos; H_neg]``.

    Sign-oriented so ``dot(v, H_pos.mean(0) - H_neg.mean(0)) >= 0``.
    """
    pos = np.asarray(H_pos, dtype=np.float64)
    neg = np.asarray(H_neg, dtype=np.float64)
    mu_pos = pos.mean(axis=0)
    mu_neg = neg.mean(axis=0)
    mu = 0.5 * (mu_pos + mu_neg)
    M = np.concatenate([pos - mu, neg - mu], axis=0)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    return _orient_sign(Vt[0], mu_pos - mu_neg)


def pairwise_pca_direction(
    D: np.ndarray,
    H_pos: np.ndarray | None = None,
    H_neg: np.ndarray | None = None,
) -> np.ndarray:
    """Top-1 PC of the centered per-pair difference matrix ``D = H_pos' - H_neg'``.

    Cancels per-pair topic/style variance that joint PCA absorbs. Sign-oriented
    toward ``H_pos.mean(0) - H_neg.mean(0)`` when provided, otherwise toward
    ``D.mean(0)``.
    """
    diffs = np.asarray(D, dtype=np.float64)
    centered = diffs - diffs.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    if H_pos is not None and H_neg is not None:
        ref = np.asarray(H_pos, dtype=np.float64).mean(axis=0) - np.asarray(
            H_neg, dtype=np.float64
        ).mean(axis=0)
    else:
        ref = diffs.mean(axis=0)
    return _orient_sign(Vt[0], ref)


def modality_shift(vl_acts: np.ndarray, tt_acts: np.ndarray) -> np.ndarray:
    """Compute modality shift vectors ``m = x_vl - x_tt``."""
    return np.asarray(vl_acts) - np.asarray(tt_acts)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors (returns ``nan`` if either is zero)."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(va, vb) / (na * nb))


def projection_magnitude(vectors: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Scalar projection ``(x · d) / ||d||^2`` for 1D or 2D ``vectors`` onto ``direction``."""
    arr = np.asarray(vectors, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d2 = float(np.dot(d, d))
    if d2 < 1e-12:
        return np.full(arr.shape[:-1], float("nan"), dtype=np.float64)
    return (arr @ d) / d2


# ── Paired-sample alignment utilities ─────────────────────────────────────────


def _parse_int_suffix(sample_id: object, prefix: str) -> int | None:
    sid = str(sample_id)
    if not sid.startswith(prefix):
        return None
    try:
        return int(sid[len(prefix) :])
    except ValueError:
        return None


def _make_prefix_pair_key_fn(
    pos_prefix: str, neg_prefix: str
) -> Callable[[object, str], Hashable | None]:
    def _fn(sid: object, role: str) -> Hashable | None:
        prefix = pos_prefix if role == "pos" else neg_prefix
        return _parse_int_suffix(sid, prefix)

    return _fn


def is_paired_source(
    pos_ids: Sequence[object],
    neg_ids: Sequence[object],
    *,
    pos_prefix: str | None = None,
    neg_prefix: str | None = None,
    pair_key_fn: Callable[[object, str], Hashable | None] | None = None,
    min_overlap_frac: float = 0.9,
) -> bool:
    """Return ``True`` iff ``pos_ids`` and ``neg_ids`` align cleanly into pairs.

    ``pair_key_fn(sample_id, role)`` is invoked with ``role in {"pos", "neg"}``.
    When omitted, falls back to ``(pos_prefix, neg_prefix)`` integer-suffix parsing.
    """
    if not pos_ids or not neg_ids:
        return False
    if pair_key_fn is None:
        if pos_prefix is None or neg_prefix is None:
            raise ValueError("Either pair_key_fn or (pos_prefix, neg_prefix) is required.")
        pair_key_fn = _make_prefix_pair_key_fn(pos_prefix, neg_prefix)
    pos_keys = [pair_key_fn(s, "pos") for s in pos_ids]
    neg_keys = [pair_key_fn(s, "neg") for s in neg_ids]
    if any(k is None for k in pos_keys) or any(k is None for k in neg_keys):
        return False
    shared = set(pos_keys) & set(neg_keys)
    if not shared:
        return False
    return len(shared) >= min_overlap_frac * min(len(pos_keys), len(neg_keys))


def pairwise_difference_matrix(
    H_pos: np.ndarray,
    pos_ids: Sequence[object],
    H_neg: np.ndarray,
    neg_ids: Sequence[object],
    *,
    pos_prefix: str | None = None,
    neg_prefix: str | None = None,
    pair_key_fn: Callable[[object, str], Hashable | None] | None = None,
    min_overlap_frac: float = 0.9,
) -> tuple[np.ndarray | None, int]:
    """Row-align paired samples and return ``(D = H_pos' - H_neg', n_pairs)``.

    Returns ``(None, 0)`` if pair structure is absent or overlap is below
    ``min_overlap_frac``.
    """
    pos = np.asarray(H_pos, dtype=np.float64)
    neg = np.asarray(H_neg, dtype=np.float64)
    if pos.shape[0] != len(pos_ids) or neg.shape[0] != len(neg_ids):
        raise ValueError(
            f"id/row count mismatch: H_pos={pos.shape[0]} vs {len(pos_ids)}, "
            f"H_neg={neg.shape[0]} vs {len(neg_ids)}"
        )
    if pair_key_fn is None:
        if pos_prefix is None or neg_prefix is None:
            raise ValueError("Either pair_key_fn or (pos_prefix, neg_prefix) is required.")
        pair_key_fn = _make_prefix_pair_key_fn(pos_prefix, neg_prefix)

    pos_keys = [pair_key_fn(s, "pos") for s in pos_ids]
    neg_keys = [pair_key_fn(s, "neg") for s in neg_ids]
    if any(k is None for k in pos_keys) or any(k is None for k in neg_keys):
        return None, 0

    pos_idx = {k: i for i, k in enumerate(pos_keys)}
    neg_idx = {k: i for i, k in enumerate(neg_keys)}
    shared = sorted(set(pos_keys) & set(neg_keys))  # type: ignore[type-var]
    if not shared or len(shared) < min_overlap_frac * min(len(pos_keys), len(neg_keys)):
        return None, 0

    pos_rows = np.array([pos_idx[k] for k in shared], dtype=np.int64)
    neg_rows = np.array([neg_idx[k] for k in shared], dtype=np.int64)
    return pos[pos_rows] - neg[neg_rows], len(shared)
