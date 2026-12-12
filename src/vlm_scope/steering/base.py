"""Base class and direction-loading helpers for activation steering interventions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def _parse_layer_key(key: int | str) -> int:
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, str):
        if key.startswith("layer_"):
            return int(key[len("layer_") :])
        return int(key)
    raise TypeError(f"Unsupported layer key {key!r}; expected int or 'layer_N'.")


def normalize_directions(
    directions: Mapping[int | str, torch.Tensor | np.ndarray],
    *,
    layers: Sequence[int] | None = None,
    normalize: bool = True,
) -> dict[int, torch.Tensor]:
    """Validate and optionally unit-normalize a per-layer direction mapping.

    Accepts keys as 0-based ``int`` or ``"layer_N"`` strings and values as 1D
    NumPy arrays or PyTorch tensors. Returns CPU ``float32`` tensors keyed by
    0-based integer layer index.
    """
    parsed: dict[int, torch.Tensor] = {}
    for raw_key, raw_vec in directions.items():
        layer_idx = _parse_layer_key(raw_key)
        tensor = (
            raw_vec.detach().cpu().to(dtype=torch.float32)
            if isinstance(raw_vec, torch.Tensor)
            else torch.as_tensor(np.asarray(raw_vec, dtype=np.float32))
        )
        if tensor.dim() != 1:
            raise ValueError(
                f"Direction for layer {layer_idx} must be 1D, got shape {tuple(tensor.shape)}."
            )
        if normalize:
            norm = float(tensor.norm().item())
            if norm < 1e-12:
                raise ValueError(f"Direction vector for layer {layer_idx} has near-zero norm.")
            tensor = tensor / norm
        parsed[layer_idx] = tensor

    if layers is not None:
        selected: dict[int, torch.Tensor] = {}
        for idx in layers:
            i = int(idx)
            if i not in parsed:
                raise KeyError(
                    f"Direction missing for layer {i}. Available: {sorted(parsed)}."
                )
            selected[i] = parsed[i]
        return selected

    return dict(sorted(parsed.items()))


def load_directions_npz(
    path: str | Path,
    *,
    layers: Sequence[int] | None = None,
    hidden_state_indexed: bool = False,
    normalize: bool = True,
) -> dict[int, torch.Tensor]:
    """Load per-layer direction vectors from an ``.npz`` archive.

    Args:
        path: Path to an ``.npz`` file with keys ``layer_{l}`` (or integer strings).
        layers: Optional subset of layer indices to load. When ``hidden_state_indexed``
            is ``True``, these refer to the 1-based ``hidden_states`` keys in the file
            and are mapped to 0-based transformer block indices ``l - 1``.
        hidden_state_indexed: Set ``True`` when loading legacy HuggingFace
            ``hidden_states``-indexed artifacts where ``layer_0`` is the embedding
            output and ``layer_l`` (``l >= 1``) corresponds to transformer block ``l - 1``.
        normalize: Unit-normalize each loaded direction vector (default ``True``).

    Returns:
        ``dict[int, torch.Tensor]`` keyed by **0-based** transformer block index.
    """
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Direction archive not found: {npz_path}")

    raw_by_key: dict[int, np.ndarray] = {}
    with np.load(str(npz_path)) as data:
        for file_key in data.files:
            raw_by_key[_parse_layer_key(file_key)] = np.asarray(data[file_key], dtype=np.float32)

    if hidden_state_indexed:
        if layers is not None:
            requested = [int(i) for i in layers]
            if any(i < 1 for i in requested):
                raise ValueError(
                    "layer_0 corresponds to pre-transformer embeddings and cannot be "
                    "converted to a transformer block hook. Use layer indices >= 1."
                )
            mapped = {}
            for key_idx in requested:
                if key_idx not in raw_by_key:
                    raise KeyError(
                        f"Direction missing for layer_{key_idx} in {npz_path}. "
                        f"Available: {sorted(raw_by_key)}."
                    )
                mapped[key_idx - 1] = raw_by_key[key_idx]
            return normalize_directions(mapped, normalize=normalize)

        mapped = {k - 1: v for k, v in raw_by_key.items() if k >= 1}
        return normalize_directions(mapped, normalize=normalize)

    return normalize_directions(raw_by_key, layers=layers, normalize=normalize)


class Intervention(ABC):
    """Abstract base class for composable inference-time steering interventions."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for logging and result tables."""

    @property
    def config(self) -> dict[str, Any]:
        """Serializable hyperparameter dictionary."""
        return {}

    @contextmanager
    @abstractmethod
    def hooks(self, model_or_wrapper: Any, **context: Any) -> Iterator[Any]:
        """Context manager activating this intervention's hooks."""

    def generate(
        self,
        wrapper: Any,
        image: Image.Image | None,
        text: str,
        *,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        """Run greedy generation under this intervention's hooks."""
        with self.hooks(wrapper, **kwargs):
            if image is not None:
                return wrapper.generate_vl(image, text, max_new_tokens=max_new_tokens)
            return wrapper.generate_text(text, max_new_tokens=max_new_tokens)
