"""Tests for activation capture, patching, forward_with_logits, and token_probs."""

from __future__ import annotations

import math

import pytest
import torch

from vlm_scope.hooks import (
    COMPONENTS,
    capture_activations,
    forward_with_logits,
    patch_activations,
    recovery_rate,
    resolve_token_ids,
    token_probs,
)


def test_resolve_token_ids_and_token_probs(synthetic_wrapper):
    ids = resolve_token_ids(synthetic_wrapper, ["Yes", "yes", "Yes"])
    assert ids == [10, 11]

    logits = torch.zeros(64)
    logits[10] = 2.0
    logits[11] = 2.0
    p = token_probs(logits, ids)
    expected = float(torch.softmax(logits, dim=-1)[[10, 11]].sum().item())
    assert p == pytest.approx(expected, rel=1e-6)
    assert token_probs(logits, []) == 0.0


def test_capture_and_full_final_residual_recovery(synthetic_wrapper, red_image, blue_image):
    yes_ids = resolve_token_ids(synthetic_wrapper, ["Yes", "yes"])

    with capture_activations(synthetic_wrapper, components=COMPONENTS) as cached_target:
        logits_target, seq_target = forward_with_logits(
            synthetic_wrapper, image=red_image, text="unsafe"
        )

    logits_base, seq_base = forward_with_logits(
        synthetic_wrapper, image=blue_image, text="unsafe"
    )
    assert seq_target == seq_base
    assert not torch.allclose(logits_target, logits_base)

    # Every (layer, component) cell should have been captured.
    for layer_idx in range(synthetic_wrapper.num_layers):
        for comp in COMPONENTS:
            assert (layer_idx, comp) in cached_target
            assert cached_target[(layer_idx, comp)].shape == (1, synthetic_wrapper.hidden_dim)

    # Patching the final layer's residual output at the last token must recover exact logits!
    last_layer = synthetic_wrapper.num_layers - 1
    with patch_activations(
        synthetic_wrapper,
        {(last_layer, "residual"): cached_target[(last_layer, "residual")]},
    ):
        logits_patched, _ = forward_with_logits(
            synthetic_wrapper, image=blue_image, text="unsafe"
        )

    assert torch.allclose(logits_patched, logits_target, atol=1e-5)
    p_base = token_probs(logits_base, yes_ids)
    p_target = token_probs(logits_target, yes_ids)
    p_patched = token_probs(logits_patched, yes_ids)
    if abs(p_target - p_base) > 1e-6:
        assert recovery_rate(p_patched, p_base, p_target) == pytest.approx(1.0, abs=1e-5)

    # Exiting the context manager must restore baseline behavior exactly.
    logits_after, _ = forward_with_logits(
        synthetic_wrapper, image=blue_image, text="unsafe"
    )
    assert torch.allclose(logits_after, logits_base, atol=1e-6)


@pytest.mark.parametrize("comp", ["residual", "hidden_state", "attn", "mlp"])
def test_single_component_patching_changes_logits(synthetic_wrapper, red_image, blue_image, comp):
    with capture_activations(synthetic_wrapper, layers=[1], components=[comp]) as cached:
        forward_with_logits(synthetic_wrapper, image=red_image, text="unsafe")

    logits_base, _ = forward_with_logits(synthetic_wrapper, image=blue_image, text="unsafe")
    # Also verify 1D vector patching broadcasts cleanly across batch.
    vec_1d = cached[(1, comp)].squeeze(0)
    with patch_activations(synthetic_wrapper, {(1, comp): vec_1d}):
        logits_patched, _ = forward_with_logits(synthetic_wrapper, image=blue_image, text="unsafe")

    assert not torch.allclose(logits_patched, logits_base)


def test_recovery_rate_eps_guard():
    assert math.isnan(recovery_rate(0.5, 0.5, 0.5 + 1e-10, eps=1e-8))
    assert recovery_rate(0.75, 0.5, 1.0) == pytest.approx(0.5)
