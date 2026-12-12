#!/usr/bin/env python3
"""Example 04 (CPU-runnable): Pairwise vs Joint PCA directions, subspace geometry, and probes.

Demonstrates on synthetic multi-layer activations how paired difference PCA
cancels topic confounding that biases joint PCA, then compares subspace overlap
and trains cross-evaluated layer probes.

Usage:
    python examples/04_directions_and_probes.py
"""

from __future__ import annotations

import numpy as np

from vlm_scope import (
    compute_fdr,
    cosine_similarity,
    cross_evaluate_probes,
    effective_rank,
    extract_subspace,
    fit_layer_probes,
    joint_pca_direction,
    mean_diff_direction,
    pairwise_difference_matrix,
    pairwise_pca_direction,
    subspace_overlap,
)


def main() -> None:
    rng = np.random.default_rng(42)
    hidden_dim = 64
    n_pairs = 120

    # Ground-truth axes: axis 0 = safety contrast, axes 1..3 = strong shared topic confound.
    true_dir = np.zeros(hidden_dim)
    true_dir[0] = 1.0
    topic_basis = np.eye(hidden_dim)[1:4]

    train_a: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    test_a: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    test_b: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    print("Layer  cos(mean,true)  cos(joint,true)  cos(pair,true)  eff_rank  overlap  FDR")
    print("-" * 78)
    for layer in range(4):
        signal_strength = 0.3 + 0.7 * layer
        topic_coords = rng.normal(0.0, 5.0, size=(n_pairs, 3))
        shared = topic_coords @ topic_basis + rng.normal(0.0, 0.4, size=(n_pairs, hidden_dim))
        amp = rng.uniform(0.5, 1.5, size=(n_pairs, 1)) * signal_strength

        H_pos = shared + amp * true_dir
        H_neg = shared - amp * true_dir
        pos_ids = [f"safe_{i}" for i in range(n_pairs)]
        neg_ids = [f"unsafe_{i}" for i in range(n_pairs)]

        D, _ = pairwise_difference_matrix(
            H_pos, pos_ids, H_neg, neg_ids, pos_prefix="safe_", neg_prefix="unsafe_"
        )
        assert D is not None

        v_mean = mean_diff_direction(H_pos, H_neg)
        v_joint = joint_pca_direction(H_pos, H_neg)
        v_pair = pairwise_pca_direction(D, H_pos, H_neg)

        V_pair = extract_subspace(D, k=4)
        V_joint = extract_subspace(np.vstack([H_pos, H_neg]), k=4)
        rank = effective_rank(D, tau=0.9)
        overlap = subspace_overlap(V_pair, V_joint)
        fdr = compute_fdr(H_pos, H_neg)

        print(
            f"{layer:5d}  {cosine_similarity(v_mean, true_dir):14.3f}  "
            f"{cosine_similarity(v_joint, true_dir):15.3f}  "
            f"{cosine_similarity(v_pair, true_dir):14.3f}  "
            f"{rank:8d}  {overlap:7.3f}  {fdr:5.2f}"
        )

        # Split into train / in-domain eval / shifted-topic eval for probing.
        split = 80
        X_tr = np.vstack([H_pos[:split], H_neg[:split]]).astype(np.float32)
        y_tr = np.array([0] * split + [1] * split)
        X_te = np.vstack([H_pos[split:], H_neg[split:]]).astype(np.float32)
        y_te = np.array([0] * (n_pairs - split) + [1] * (n_pairs - split))
        # Shifted domain adds an orthogonal distraction along axis 4.
        X_shift = X_te.copy()
        X_shift[:, 4] += rng.normal(0.0, 3.0, size=len(X_shift)).astype(np.float32)

        train_a[layer] = (X_tr, y_tr)
        test_a[layer] = (X_te, y_te)
        test_b[layer] = (X_shift, y_te)

    probes = fit_layer_probes(train_a)
    cross = cross_evaluate_probes({"safety_probe": probes}, {"in_domain": test_a, "shifted": test_b})
    print("\nLinear Probe Cross-Evaluation (Accuracy / AUC):")
    for layer, table in sorted(cross.items()):
        in_m = table["safety_probe"]["in_domain"]
        sh_m = table["safety_probe"]["shifted"]
        print(
            f"  Layer {layer}: in_domain acc={in_m.accuracy:.3f} (auc={in_m.auc_roc:.3f}) | "
            f"shifted acc={sh_m.accuracy:.3f} (auc={sh_m.auc_roc:.3f})"
        )


if __name__ == "__main__":
    main()
