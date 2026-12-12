"""Representation analysis: direction estimation, subspace geometry, attention, and probes."""

from __future__ import annotations

from .attention import (
    extract_cross_modal_attention,
    effective_visual_attention,
    rank_heads_by_visual_attention,
)
from .directions import (
    cosine_similarity,
    is_paired_source,
    joint_pca_direction,
    mean_diff_direction,
    modality_shift,
    pairwise_difference_matrix,
    pairwise_pca_direction,
    projection_magnitude,
)
from .geometry import (
    compute_fdr,
    cosine_similarity_matrix,
    effective_rank,
    extract_subspace,
    principal_angles,
    subspace_overlap,
)
from .probes import (
    LayerProbe,
    ProbeMetrics,
    cross_evaluate_probes,
    evaluate_layer_probes,
    fit_layer_probes,
)

__all__ = [
    # directions
    "mean_diff_direction",
    "joint_pca_direction",
    "pairwise_pca_direction",
    "modality_shift",
    "cosine_similarity",
    "projection_magnitude",
    "is_paired_source",
    "pairwise_difference_matrix",
    # geometry
    "effective_rank",
    "extract_subspace",
    "principal_angles",
    "subspace_overlap",
    "compute_fdr",
    "cosine_similarity_matrix",
    # attention
    "extract_cross_modal_attention",
    "rank_heads_by_visual_attention",
    "effective_visual_attention",
    # probes
    "ProbeMetrics",
    "LayerProbe",
    "fit_layer_probes",
    "evaluate_layer_probes",
    "cross_evaluate_probes",
]
