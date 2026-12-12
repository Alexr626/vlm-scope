"""Projection ablation (directional erasure) and reference-shift steering interventions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from PIL import Image

from vlm_scope.hooks.residual import PositionSpec, capture_residual, edit_residual

from .base import Intervention, normalize_directions


class ProjectionAblation(Intervention):
    """Erase or dampen the residual component along ``d_l``:

    ``x' = x - alpha * ((x · d_l) / ||d_l||^2) * d_l``.

    At ``alpha = 1.0``, ``x'`` is strictly orthogonal to ``d_l``.
    """

    def __init__(
        self,
        directions: Mapping[int | str, torch.Tensor | np.ndarray],
        *,
        alpha: float = 1.0,
        layers: Sequence[int] | None = None,
        site: str = "output",
        schedule: str = "prefill",
        positions: PositionSpec = "last",
        normalize: bool = True,
    ) -> None:
        self._directions = normalize_directions(
            directions, layers=layers, normalize=normalize
        )
        self.alpha = float(alpha)
        self.layers = list(self._directions.keys())
        self.site = site
        self.schedule = schedule
        self.positions = positions
        self.normalize = normalize

    @property
    def name(self) -> str:
        return "projection_ablation"

    @property
    def config(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "layers": self.layers,
            "site": self.site,
            "schedule": self.schedule,
            "positions": repr(self.positions) if not isinstance(self.positions, str) else self.positions,
            "normalize": self.normalize,
        }

    @contextmanager
    def hooks(self, model_or_wrapper: Any, **_context: Any) -> Iterator[dict[int, int]]:
        directions = self._directions
        alpha = self.alpha

        def _edit(hidden: torch.Tensor, layer_idx: int, _call_idx: int) -> torch.Tensor:
            if alpha == 0.0:
                return hidden
            x = hidden.float()
            d = directions[layer_idx].to(device=x.device, dtype=torch.float32)
            denom = (d * d).sum().clamp(min=1e-12)
            coef = (x * d).sum(dim=-1, keepdim=True) / denom
            return (x - alpha * coef * d).to(dtype=hidden.dtype)

        with edit_residual(
            model_or_wrapper,
            self.layers,
            _edit,
            site=self.site,
            schedule=self.schedule,
            positions=self.positions,
        ) as counts:
            yield counts


class ReferenceShiftSteering(Intervention):
    """Subtract the projection of a reference-relative shift ``m_l = x - x_ref_l`` onto ``d_l``:

    ``x' = x - alpha * (((x - x_ref_l) · d_l) / ||d_l||^2) * d_l``.

    Generalizes ShiftDC / CompSafetyShift (where ``x_ref_l`` is the text-only
    caption+query activation at layer ``l`` and ``d_l`` is a safety direction).
    """

    def __init__(
        self,
        directions: Mapping[int | str, torch.Tensor | np.ndarray],
        *,
        alpha: float = 1.0,
        layers: Sequence[int] | None = None,
        site: str = "output",
        schedule: str = "prefill",
        positions: PositionSpec = "last",
        normalize: bool = True,
    ) -> None:
        self._directions = normalize_directions(
            directions, layers=layers, normalize=normalize
        )
        self.alpha = float(alpha)
        self.layers = list(self._directions.keys())
        self.site = site
        self.schedule = schedule
        self.positions = positions
        self.normalize = normalize

    @property
    def name(self) -> str:
        return "reference_shift_steering"

    @property
    def config(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "layers": self.layers,
            "site": self.site,
            "schedule": self.schedule,
            "positions": repr(self.positions) if not isinstance(self.positions, str) else self.positions,
            "normalize": self.normalize,
        }

    @contextmanager
    def hooks(
        self,
        model_or_wrapper: Any,
        *,
        reference_activations: Mapping[int, torch.Tensor] | None = None,
        **_context: Any,
    ) -> Iterator[dict[int, int]]:
        directions = self._directions
        alpha = self.alpha
        ref_map = reference_activations

        def _edit(hidden: torch.Tensor, layer_idx: int, _call_idx: int) -> torch.Tensor:
            if alpha == 0.0 or ref_map is None or layer_idx not in ref_map:
                return hidden
            x = hidden.float()
            d = directions[layer_idx].to(device=x.device, dtype=torch.float32)
            x_ref = ref_map[layer_idx].to(device=x.device, dtype=torch.float32)
            while x_ref.dim() < x.dim():
                x_ref = x_ref.unsqueeze(0)
            m = x - x_ref
            denom = (d * d).sum().clamp(min=1e-12)
            coef = (m * d).sum(dim=-1, keepdim=True) / denom
            return (x - alpha * coef * d).to(dtype=hidden.dtype)

        with edit_residual(
            model_or_wrapper,
            self.layers,
            _edit,
            site=self.site,
            schedule=self.schedule,
            positions=self.positions,
        ) as counts:
            yield counts

    def generate(
        self,
        wrapper: Any,
        image: Image.Image | None,
        text: str,
        *,
        max_new_tokens: int = 256,
        reference_text: str | None = None,
        reference_activations: Mapping[int, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate with automatic reference capture when ``reference_text`` is provided."""
        ref_acts = reference_activations
        if ref_acts is None and image is not None and reference_text is not None:
            with capture_residual(
                wrapper,
                self.layers,
                site=self.site,
                schedule="prefill",
                positions=self.positions,
                to_cpu=False,
                dtype=torch.float32,
            ) as ref_store:
                wrapper.forward_text(reference_text)
            ref_acts = dict(ref_store)

        with self.hooks(wrapper, reference_activations=ref_acts, **kwargs):
            if image is not None:
                return wrapper.generate_vl(image, text, max_new_tokens=max_new_tokens)
            return wrapper.generate_text(text, max_new_tokens=max_new_tokens)
