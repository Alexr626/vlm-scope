"""Norm-preserving geodesic (spherical) activation steering intervention."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from vlm_scope.hooks.residual import PositionSpec, edit_residual

from .base import Intervention, normalize_directions

_VALID_MODES = ("angle", "interpolate")


def rotate_spherical(
    x: torch.Tensor,
    direction: torch.Tensor,
    alpha: float,
    *,
    mode: str = "angle",
    clamp: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Rotate vectors ``x`` along the great circle toward/away from unit ``direction``.

    Preserves the L2 norm ``||x'||_2 == ||x||_2`` for every token vector.

    Args:
        x: Activation tensor of shape ``(..., D)``.
        direction: 1D direction vector of shape ``(D,)`` (unit-normalized internally).
        alpha: Steering magnitude.
            - In ``mode="angle"``: rotation angle in radians (``alpha > 0`` moves
              toward ``direction``, ``alpha < 0`` moves away from ``direction``).
            - In ``mode="interpolate"``: SLERP fraction in ``[-1, 1]`` (``alpha > 0``
              interpolates toward ``+direction``, ``alpha < 0`` toward ``-direction``).
        mode: ``"angle"`` (default) or ``"interpolate"``.
        clamp: In ``mode="angle"``, clamp the resulting angle to ``[0, pi]`` so
            large ``alpha`` stops at ``±direction`` rather than overshooting.
        eps: Numerical guard for near-zero or collinear vectors.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if alpha == 0.0:
        return x

    orig_dtype = x.dtype
    x_f = x.float()
    d = direction.to(device=x_f.device, dtype=torch.float32)
    d = d / d.norm().clamp(min=eps)

    r = x_f.norm(dim=-1, keepdim=True)
    x_hat = x_f / r.clamp(min=eps)

    cos_theta = (x_hat * d).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    u = x_hat - cos_theta * d
    sin_theta = u.norm(dim=-1, keepdim=True)

    valid = (r > eps) & (sin_theta > eps)
    u_hat = u / sin_theta.clamp(min=eps)
    theta0 = torch.atan2(sin_theta, cos_theta)  # in [0, pi]

    if mode == "angle":
        theta_new = theta0 - float(alpha)
        if clamp:
            theta_new = theta_new.clamp(0.0, math.pi)
    else:
        a = max(-1.0, min(1.0, float(alpha)))
        if a >= 0.0:
            theta_new = (1.0 - a) * theta0
        else:
            theta_new = theta0 + (-a) * (math.pi - theta0)

    x_rot = r * (torch.cos(theta_new) * d + torch.sin(theta_new) * u_hat)
    x_out = torch.where(valid, x_rot, x_f)
    return x_out.to(dtype=orig_dtype)


class SphericalSteering(Intervention):
    """Norm-preserving spherical steering along great circles on ``S^{d-1}``."""

    def __init__(
        self,
        directions: Mapping[int | str, torch.Tensor | np.ndarray],
        *,
        alpha: float = 0.25,
        layers: Sequence[int] | None = None,
        mode: str = "angle",
        clamp: bool = True,
        site: str = "output",
        schedule: str = "prefill",
        positions: PositionSpec = "last",
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        self._directions = normalize_directions(directions, layers=layers, normalize=True)
        self.alpha = float(alpha)
        self.layers = list(self._directions.keys())
        self.mode = mode
        self.clamp = clamp
        self.site = site
        self.schedule = schedule
        self.positions = positions

    @property
    def name(self) -> str:
        return "spherical_steering"

    @property
    def config(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "layers": self.layers,
            "mode": self.mode,
            "clamp": self.clamp,
            "site": self.site,
            "schedule": self.schedule,
            "positions": repr(self.positions) if not isinstance(self.positions, str) else self.positions,
        }

    @contextmanager
    def hooks(self, model_or_wrapper: Any, **_context: Any) -> Iterator[dict[int, int]]:
        directions = self._directions
        alpha = self.alpha
        mode = self.mode
        clamp = self.clamp

        def _edit(hidden: torch.Tensor, layer_idx: int, _call_idx: int) -> torch.Tensor:
            return rotate_spherical(
                hidden,
                directions[layer_idx],
                alpha,
                mode=mode,
                clamp=clamp,
            )

        with edit_residual(
            model_or_wrapper,
            self.layers,
            _edit,
            site=self.site,
            schedule=self.schedule,
            positions=self.positions,
        ) as counts:
            yield counts
