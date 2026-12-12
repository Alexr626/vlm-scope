"""Tests for directions, subspace geometry, cross-modal attention, and linear probes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vlm_scope.analysis import (
    compute_fdr,
    cosine_similarity,
    cosine_similarity_matrix,
    cross_evaluate_probes,
    effective_rank,
    effective_visual_attention,
    evaluate_layer_probes,
    extract_cross_modal_attention,
    extract_subspace,
    fit_layer_probes,
    is_paired_source,
    joint_pca_direction,
    mean_diff_direction,
    modality_shift,
    pairwise_difference_matrix,
    pairwise_pca_direction,
    principal_angles,
    projection_magnitude,
    rank_heads_by_visual_attention,
    subspace_overlap,
)


def test_directions_pairwise_beats_joint_under_topic_confound():
    rng = np.random.default_rng(42)
    d = 32
    n_pairs = 80
    true_signal = np.zeros(d)
    true_signal[0] = 1.0
    confound = np.zeros(d)
    confound[1] = 1.0

    # Large shared topic variance along axis 1; smaller safety contrast along axis 0.
    topic_scores = rng.normal(0.0, 10.0, size=(n_pairs, 1))
    base = topic_scores * confound + rng.normal(0.0, 0.2, size=(n_pairs, d))
    signal_amp = rng.uniform(0.5, 2.5, size=(n_pairs, 1))
    H_pos = base + signal_amp * true_signal
    H_neg = base - signal_amp * true_signal

    pos_ids = [f"safe_{i}" for i in range(n_pairs)]
    neg_ids = [f"unsafe_{i}" for i in range(n_pairs)]
    assert is_paired_source(pos_ids, neg_ids, pos_prefix="safe_", neg_prefix="unsafe_")

    D, count = pairwise_difference_matrix(
        H_pos, pos_ids, H_neg, neg_ids, pos_prefix="safe_", neg_prefix="unsafe_"
    )
    assert D is not None and count == n_pairs

    v_mean = mean_diff_direction(H_pos, H_neg)
    v_joint = joint_pca_direction(H_pos, H_neg)
    v_pair = pairwise_pca_direction(D, H_pos, H_neg)

    # All methods must be sign-oriented positively toward (H_pos - H_neg).
    diff_mean = H_pos.mean(axis=0) - H_neg.mean(axis=0)
    assert np.dot(v_mean, diff_mean) > 0
    assert np.dot(v_joint, diff_mean) >= 0
    assert np.dot(v_pair, diff_mean) > 0

    # Pairwise PCA cancels the shared topic confound and recovers true_signal cleanly,
    # whereas joint PCA is pulled onto the dominant topic axis.
    assert cosine_similarity(v_pair, true_signal) > 0.98
    assert abs(cosine_similarity(v_joint, true_signal)) < 0.2

    # Modality shift + projection helpers
    shift = modality_shift(H_pos, H_neg)
    assert np.allclose(shift, D)
    projs = projection_magnitude(shift, true_signal)
    assert np.all(projs > 0)


def test_geometry_subspace_and_fdr():
    rng = np.random.default_rng(7)
    # Exact rank-3 matrix in R^16
    A = rng.normal(size=(40, 3))
    B = rng.normal(size=(3, 16))
    M = A @ B
    assert effective_rank(M, tau=0.999) == 3

    V1 = extract_subspace(M, k=3)
    assert V1.shape == (3, 16)
    assert np.allclose(V1 @ V1.T, np.eye(3), atol=1e-6)

    # Identical subspace (under random orthogonal rotation within span) -> overlap == 1.0
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    V1_rot = Q @ V1
    assert np.allclose(principal_angles(V1, V1_rot), np.zeros(3), atol=1e-5)
    assert subspace_overlap(V1, V1_rot) == pytest.approx(1.0, abs=1e-5)

    # Orthogonal subspace -> overlap == 0.0
    e_a = np.eye(16)[:3]
    e_b = np.eye(16)[3:6]
    assert subspace_overlap(e_a, e_b) == pytest.approx(0.0, abs=1e-6)

    # FDR: well-separated Gaussians >> overlapping Gaussians
    sep_a = rng.normal(loc=3.0, scale=0.5, size=(30, 8))
    sep_b = rng.normal(loc=-3.0, scale=0.5, size=(30, 8))
    ov_a = rng.normal(loc=0.0, scale=1.0, size=(30, 8))
    ov_b = rng.normal(loc=0.1, scale=1.0, size=(30, 8))
    assert compute_fdr(sep_a, sep_b) > compute_fdr(ov_a, ov_b) * 10.0

    # Cosine similarity matrix: symmetric with unit diagonal
    vecs = rng.normal(size=(5, 10))
    sim = cosine_similarity_matrix(vecs)
    assert sim.shape == (5, 5)
    assert np.allclose(sim, sim.T, atol=1e-6)
    assert np.allclose(np.diag(sim), np.ones(5), atol=1e-6)


def test_cross_modal_attention_ranking():
    # 2 layers, 3 heads, seq_len=8; image span = [1, 5), text = [5, 6, 7]
    attns = [torch.full((1, 3, 8, 8), 0.01) for _ in range(2)]
    # Plant strong visual attention on (layer=1, head=2) and (layer=0, head=1)
    attns[1][0, 2, 5:, 1:5] = 0.25
    attns[0][0, 1, 5:, 1:5] = 0.15

    cm = extract_cross_modal_attention(attns, text_positions=[5, 6, 7], img_start=1, img_end=5)
    assert len(cm) == 6
    assert cm[(1, 2)].shape == (4,)

    top2 = rank_heads_by_visual_attention(cm, top_n=2)
    assert top2 == [(1, 2), (0, 1)]

    eff = effective_visual_attention(cm, top2)
    assert eff.shape == (4,)
    assert np.allclose(eff, np.full(4, 0.20), atol=1e-5)


def test_layer_probes_and_cross_evaluation():
    rng = np.random.default_rng(123)
    d = 12
    true_w = np.zeros(d)
    true_w[0] = 1.0

    def _make_data(separable: bool, n: int = 80):
        X = rng.normal(size=(n, d)).astype(np.float32)
        y = np.array([0] * (n // 2) + [1] * (n // 2))
        if separable:
            X[: n // 2, 0] -= 2.5
            X[n // 2 :, 0] += 2.5
        return X, y

    train_by_layer = {0: _make_data(False), 1: _make_data(True)}
    test_by_layer = {0: _make_data(False, 40), 1: _make_data(True, 40)}

    probes = fit_layer_probes(train_by_layer, standardize=True)
    assert sorted(probes.keys()) == [0, 1]
    assert abs(cosine_similarity(probes[1].direction, true_w)) > 0.85

    eval_res = evaluate_layer_probes(probes, test_by_layer)
    assert eval_res[1].accuracy is not None and eval_res[1].accuracy > 0.9
    assert eval_res[1].auc_roc is not None and eval_res[1].auc_roc > 0.95

    cross = cross_evaluate_probes({"probe_a": probes}, {"test_a": test_by_layer})
    assert cross[1]["probe_a"]["test_a"].accuracy == eval_res[1].accuracy
