"""Forward hooks for residual capture/editing, activation patching, and attention knockout."""

from __future__ import annotations

from .attention import attention_knockout
from .patching import (
    COMPONENTS,
    capture_activations,
    forward_with_logits,
    patch_activations,
    recovery_rate,
    resolve_token_ids,
    token_probs,
)
from .residual import ResidualStore, capture_residual, edit_residual

__all__ = [
    "ResidualStore",
    "capture_residual",
    "edit_residual",
    "COMPONENTS",
    "capture_activations",
    "patch_activations",
    "forward_with_logits",
    "resolve_token_ids",
    "token_probs",
    "recovery_rate",
    "attention_knockout",
]
