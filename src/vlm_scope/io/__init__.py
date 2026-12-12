"""Activation caching, matrix loading, and JSON/NPZ I/O utilities."""

from __future__ import annotations

from .cache import (
    ActivationCache,
    cleanup_gpu,
    get_last_token_activations,
    load_activation_matrix,
    load_json,
    load_modality_shift_matrix,
    load_npz,
    save_json,
    save_npz,
)

__all__ = [
    "ActivationCache",
    "get_last_token_activations",
    "load_activation_matrix",
    "load_modality_shift_matrix",
    "save_json",
    "load_json",
    "save_npz",
    "load_npz",
    "cleanup_gpu",
]
