"""Tests for attention_knockout context manager on synthetic attention modules."""

from __future__ import annotations

import pytest
import torch

from vlm_scope.hooks import attention_knockout
from vlm_scope.models import get_internals


def test_attention_knockout_zeros_targeted_edges_and_preserves_rest(synthetic_wrapper, red_image):
    _, base_attns, input_ids = synthetic_wrapper.forward_vl(
        red_image, "safe", output_attentions=True
    )
    img_start, img_end = synthetic_wrapper.get_image_token_span(input_ids)
    assert img_start is not None and img_end is not None
    # Verify baseline actually attends to visual tokens at layer 0.
    assert float(base_attns[0][0, :, -1, img_start:img_end].sum()) > 0.05

    with attention_knockout(
        synthetic_wrapper,
        layers=[0],
        query_positions="last",
        key_positions=range(img_start, img_end),
    ):
        _, ko_attns, _ = synthetic_wrapper.forward_vl(
            red_image, "safe", output_attentions=True
        )

    # Layer 0 last-query -> visual-key attention must be identically zero.
    assert torch.allclose(
        ko_attns[0][0, :, -1, img_start:img_end],
        torch.zeros_like(ko_attns[0][0, :, -1, img_start:img_end]),
        atol=1e-6,
    )
    # Row probabilities at the knocked-out query still sum to 1 over remaining keys.
    assert torch.allclose(
        ko_attns[0][0, :, -1, :].sum(dim=-1),
        torch.ones(ko_attns[0].shape[1]),
        atol=1e-5,
    )
    # Non-targeted query positions (e.g. second-to-last) at layer 0 are unchanged.
    assert torch.allclose(
        ko_attns[0][0, :, :-1, :], base_attns[0][0, :, :-1, :], atol=1e-5
    )

    # After context exit, attention returns identically to baseline.
    _, after_attns, _ = synthetic_wrapper.forward_vl(
        red_image, "safe", output_attentions=True
    )
    assert torch.allclose(after_attns[0], base_attns[0], atol=1e-6)


def test_attention_knockout_head_selective_and_explicit_mask(synthetic_wrapper):
    inputs = synthetic_wrapper.prepare_text("safe unsafe yes no")
    seq_len = inputs["input_ids"].shape[1]

    # Build an explicit 4D causal additive mask.
    causal = torch.zeros((1, 1, seq_len, seq_len))
    upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
    causal[:, :, upper] = torch.finfo(causal.dtype).min

    with torch.no_grad():
        base_out = synthetic_wrapper.model(
            input_ids=inputs["input_ids"],
            attention_mask=causal,
            output_attentions=True,
        )

    with attention_knockout(
        synthetic_wrapper,
        layers=[1],
        query_positions=[-1],
        key_positions=[1, 2],
        heads=[0, 2],
    ):
        with torch.no_grad():
            ko_out = synthetic_wrapper.model(
                input_ids=inputs["input_ids"],
                attention_mask=causal,
                output_attentions=True,
            )

    # Heads 0 and 2 blocked at (-1, [1, 2]); heads 1 and 3 untouched.
    assert torch.allclose(ko_out.attentions[1][0, [0, 2], -1, 1:3], torch.zeros(2, 2), atol=1e-6)
    assert torch.allclose(
        ko_out.attentions[1][0, [1, 3], -1, :],
        base_out.attentions[1][0, [1, 3], -1, :],
        atol=1e-5,
    )


def test_attention_knockout_cleanup_on_exception(synthetic_wrapper):
    internals = get_internals(synthetic_wrapper)
    attn0 = internals.attn(0)
    with pytest.raises(RuntimeError, match="abort"):
        with attention_knockout(
            synthetic_wrapper, layers=[0], query_positions="last", key_positions=[0]
        ):
            raise RuntimeError("abort")
    assert len(attn0._forward_pre_hooks) == 0
