"""Tests for capture_residual and edit_residual hooks."""

from __future__ import annotations

import pytest
import torch

from vlm_scope.hooks import capture_residual, edit_residual
from vlm_scope.models import get_internals


def test_capture_residual_sites_and_positions(synthetic_wrapper, red_image):
    with (
        capture_residual(synthetic_wrapper, layers=[0, 1, 2], site="input", positions="all") as cap_in,
        capture_residual(synthetic_wrapper, layers=[0, 1, 2], site="normed", positions="all") as cap_norm,
        capture_residual(synthetic_wrapper, layers=[0, 1, 2], site="output", positions="all") as cap_out,
    ):
        hidden_states, _, input_ids = synthetic_wrapper.forward_vl(red_image, "safe")

    seq_len = input_ids.shape[1]
    for layer_idx in (0, 1, 2):
        assert cap_in[layer_idx].shape == (1, seq_len, synthetic_wrapper.hidden_dim)
        assert cap_norm[layer_idx].shape == (1, seq_len, synthetic_wrapper.hidden_dim)
        assert cap_out[layer_idx].shape == (1, seq_len, synthetic_wrapper.hidden_dim)
        # hidden_states[0] is embeddings; hidden_states[l + 1] is output of block l.
        assert torch.allclose(cap_in[layer_idx], hidden_states[layer_idx].cpu(), atol=1e-5)
        assert torch.allclose(cap_out[layer_idx], hidden_states[layer_idx + 1].cpu(), atol=1e-5)
        assert not torch.allclose(cap_in[layer_idx], cap_norm[layer_idx])


def test_capture_residual_explicit_positions(synthetic_wrapper, red_image):
    with capture_residual(
        synthetic_wrapper, layers=[1], site="output", positions=[0, 2, -1]
    ) as cap_idx:
        hidden_states, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    expected = hidden_states[2][:, [0, 2, -1], :].cpu()
    assert torch.allclose(cap_idx[1], expected, atol=1e-5)


@pytest.mark.parametrize("use_tuple", [True, False])
@pytest.mark.parametrize("site", ["input", "normed", "output"])
def test_edit_residual_tuple_and_tensor_outputs(
    synthetic_wrapper, synthetic_wrapper_tensor_out, red_image, use_tuple, site
):
    wrapper = synthetic_wrapper if use_tuple else synthetic_wrapper_tensor_out
    base_hidden, _, _ = wrapper.forward_vl(red_image, "safe")

    delta = torch.full((wrapper.hidden_dim,), 0.5)

    def _add(h: torch.Tensor, _layer: int, _call_idx: int) -> torch.Tensor:
        return h + delta.to(device=h.device, dtype=h.dtype)

    with edit_residual(wrapper, layers=[1], edit_fn=_add, site=site, positions="last") as counts:
        edited_hidden, _, _ = wrapper.forward_vl(red_image, "safe")

    assert counts[1] == 1
    assert not torch.allclose(edited_hidden[-1][:, -1, :], base_hidden[-1][:, -1, :])
    if site == "output":
        # Exact shift at layer 1 output's last token; earlier tokens untouched.
        assert torch.allclose(
            edited_hidden[2][:, -1, :], base_hidden[2][:, -1, :] + delta, atol=1e-5
        )
        assert torch.allclose(edited_hidden[2][:, :-1, :], base_hidden[2][:, :-1, :], atol=1e-5)


def test_schedule_prefill_decode_all_call_idx(synthetic_wrapper, red_image):
    with (
        capture_residual(synthetic_wrapper, layers=[0], schedule="prefill") as cap_prefill,
        capture_residual(synthetic_wrapper, layers=[0], schedule="decode") as cap_decode,
        capture_residual(synthetic_wrapper, layers=[0], schedule="all") as cap_all,
    ):
        # max_new_tokens=3 -> 1 prefill call (call_idx=0) + 2 decode calls (call_idx=1, 2)
        synthetic_wrapper.generate_vl(red_image, "safe", max_new_tokens=3)

    assert cap_prefill.call_counts[0] == 3
    assert len(cap_prefill.calls[0]) == 1
    assert len(cap_decode.calls[0]) == 2
    assert len(cap_all.calls[0]) == 3

    seen_calls: list[int] = []

    def _track(h: torch.Tensor, _layer: int, call_idx: int) -> torch.Tensor:
        seen_calls.append(call_idx)
        return h

    with edit_residual(synthetic_wrapper, layers=[0], edit_fn=_track, schedule="decode"):
        synthetic_wrapper.generate_vl(red_image, "safe", max_new_tokens=3)

    assert seen_calls == [1, 2]


def test_hook_cleanup_on_exception(synthetic_wrapper):
    internals = get_internals(synthetic_wrapper)
    layer0 = internals.layer(0)
    ln0 = internals.input_layernorm(0)

    def _boom(_h: torch.Tensor, _layer: int, _call_idx: int) -> torch.Tensor:
        raise RuntimeError("boom")

    for site in ("input", "normed", "output"):
        with pytest.raises(RuntimeError, match="boom"):
            with edit_residual(synthetic_wrapper, layers=[0], edit_fn=_boom, site=site):
                synthetic_wrapper.forward_text("safe")

        assert len(layer0._forward_hooks) == 0
        assert len(layer0._forward_pre_hooks) == 0
        assert len(ln0._forward_hooks) == 0
