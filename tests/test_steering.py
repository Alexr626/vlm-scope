"""Tests for AdditiveSteering, ProjectionAblation, ReferenceShiftSteering, and SphericalSteering."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import HIDDEN_DIM
from vlm_scope.hooks import capture_residual
from vlm_scope.steering import (
    AdditiveSteering,
    ProjectionAblation,
    ReferenceShiftSteering,
    SphericalSteering,
    load_directions_npz,
)
from vlm_scope.steering.spherical import rotate_spherical


def _unit_dir(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(HIDDEN_DIM, generator=g)
    return v / v.norm()


def test_additive_steering(synthetic_wrapper, red_image):
    d = _unit_dir(1)
    base_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    steer = AdditiveSteering({1: d}, alpha=2.5, schedule="prefill", positions="last")
    with steer.hooks(synthetic_wrapper):
        steered_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    # Block 1 output is hidden_states[2].
    assert torch.allclose(steered_h[2][0, -1, :], base_h[2][0, -1, :] + 2.5 * d, atol=1e-5)
    assert torch.allclose(steered_h[2][0, :-1, :], base_h[2][0, :-1, :], atol=1e-5)

    # alpha=0 is an exact no-op.
    noop = AdditiveSteering({1: d}, alpha=0.0)
    with noop.hooks(synthetic_wrapper):
        noop_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")
    assert torch.allclose(noop_h[-1], base_h[-1], atol=1e-6)


def test_projection_ablation_erases_direction(synthetic_wrapper, red_image):
    d = _unit_dir(2)
    base_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    ablate = ProjectionAblation({1: d}, alpha=1.0, schedule="prefill", positions="last")
    with ablate.hooks(synthetic_wrapper):
        ablated_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    # Residual at block 1 last token must be strictly orthogonal to d.
    dot_after = float(torch.dot(ablated_h[2][0, -1, :], d).item())
    assert abs(dot_after) < 1e-5

    # Component orthogonal to d must be preserved identically.
    x0 = base_h[2][0, -1, :]
    expected = x0 - torch.dot(x0, d) * d
    assert torch.allclose(ablated_h[2][0, -1, :], expected, atol=1e-5)


def test_reference_shift_steering(synthetic_wrapper, red_image):
    d = _unit_dir(3)
    with capture_residual(synthetic_wrapper, layers=[1], positions="last") as ref_acts:
        synthetic_wrapper.forward_text("Image description: red square\n\nsafe")

    base_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")
    steer = ReferenceShiftSteering({1: d}, alpha=1.5, schedule="prefill", positions="last")

    # Without reference_activations -> safe no-op.
    with steer.hooks(synthetic_wrapper, reference_activations=None):
        noop_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")
    assert torch.allclose(noop_h[-1], base_h[-1], atol=1e-6)

    # With reference_activations -> exact closed-form modality-shift subtraction.
    with steer.hooks(synthetic_wrapper, reference_activations=ref_acts):
        steered_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    x_vl = base_h[2][0, -1, :]
    x_ref = ref_acts[1][0]
    m = x_vl - x_ref
    expected = x_vl - 1.5 * torch.dot(m, d) * d
    assert torch.allclose(steered_h[2][0, -1, :], expected, atol=1e-5)

    # End-to-end generate() with automatic reference_text capture.
    text_out = steer.generate(
        synthetic_wrapper,
        red_image,
        "safe",
        max_new_tokens=3,
        reference_text="Image description: red square\n\nsafe",
    )
    assert isinstance(text_out, str)


@pytest.mark.parametrize("mode", ["angle", "interpolate"])
@pytest.mark.parametrize("alpha", [0.4, -0.4])
def test_spherical_steering_preserves_norm_and_moves_cosine(synthetic_wrapper, red_image, mode, alpha):
    d = _unit_dir(4)
    base_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    steer = SphericalSteering({1: d}, alpha=alpha, mode=mode, schedule="prefill", positions="last")
    with steer.hooks(synthetic_wrapper):
        steered_h, _, _ = synthetic_wrapper.forward_vl(red_image, "safe")

    x_before = base_h[2][0, -1, :]
    x_after = steered_h[2][0, -1, :]
    assert float(x_after.norm()) == pytest.approx(float(x_before.norm()), rel=1e-5)

    cos_before = float(torch.dot(x_before, d) / x_before.norm())
    cos_after = float(torch.dot(x_after, d) / x_after.norm())
    if alpha > 0:
        assert cos_after > cos_before
    else:
        assert cos_after < cos_before


def test_rotate_spherical_edge_cases():
    d = _unit_dir(5)
    # Zero vector stays zero with no NaNs.
    zero = torch.zeros(1, HIDDEN_DIM)
    out_zero = rotate_spherical(zero, d, alpha=0.5)
    assert torch.allclose(out_zero, zero)
    assert not torch.isnan(out_zero).any()

    # Already-collinear vector stays unchanged and preserves norm.
    collinear = (3.5 * d).unsqueeze(0)
    out_col = rotate_spherical(collinear, d, alpha=0.5)
    assert torch.allclose(out_col, collinear, atol=1e-5)

    # Batch of random vectors preserves every L2 norm strictly.
    g = torch.Generator().manual_seed(99)
    batch = torch.randn(10, HIDDEN_DIM, generator=g)
    rotated = rotate_spherical(batch, d, alpha=0.7, mode="angle")
    assert torch.allclose(rotated.norm(dim=-1), batch.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_load_directions_npz_indexing(tmp_path):
    npz_path = tmp_path / "dirs.npz"
    vecs = {f"layer_{i}": np.ones(HIDDEN_DIM, dtype=np.float32) * (i + 1) for i in range(4)}
    np.savez(npz_path, **vecs)

    # 0-based direct load
    d0 = load_directions_npz(npz_path, layers=[0, 2], hidden_state_indexed=False)
    assert sorted(d0.keys()) == [0, 2]
    assert float(d0[0].norm()) == pytest.approx(1.0, rel=1e-5)

    # 1-based hidden_states -> 0-based transformer blocks
    d1 = load_directions_npz(npz_path, layers=[1, 3], hidden_state_indexed=True)
    assert sorted(d1.keys()) == [0, 2]

    # Reject layer_0 when hidden_state_indexed=True
    with pytest.raises(ValueError, match="layer_0"):
        load_directions_npz(npz_path, layers=[0, 1], hidden_state_indexed=True)
