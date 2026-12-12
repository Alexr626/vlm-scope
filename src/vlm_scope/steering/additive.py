"""Additive residual-stream steering intervention."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from vlm_scope.hooks.residual import PositionSpec, edit_residual

from .base import Intervention, normalize_directions


class AdditiveSteering(Intervention):
    """Add a scaled per-layer steering vector to the residual stream: ``x' = x + alpha * d_l``."""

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
        return "additive_steering"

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
            d = directions[layer_idx].to(device=hidden.device, dtype=hidden.dtype)
            return hidden + alpha * d

        with edit_residual(
            model_or_wrapper,
            self.layers,
            _edit,
            site=self.site,
            schedule=self.schedule,
            positions=self.positions,
        ) as counts:
            yield counts
