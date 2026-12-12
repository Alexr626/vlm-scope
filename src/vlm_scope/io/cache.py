"""On-disk activation cache, matrix loaders, and JSON/NPZ helpers."""

from __future__ import annotations

import gc
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


def cleanup_gpu() -> None:
    """Run garbage collection and release cached CUDA memory if available."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_last_token_activations(
    hidden_states: Sequence[torch.Tensor],
) -> dict[int, np.ndarray]:
    """Extract last-token hidden states per layer as ``float32`` NumPy vectors."""
    return {
        layer_idx: hidden_states[layer_idx][0, -1, :].detach().cpu().float().numpy()
        for layer_idx in range(len(hidden_states))
    }


class ActivationCache:
    """Disk-backed ``.npz`` cache for per-sample per-layer activations + JSON metadata.

    Files are stored as ``{cache_dir}/sample_{sample_id}_{suffix}.npz`` with keys
    ``"layer_{l}"``. Optional dataset/run metadata is stored at ``{cache_dir}/metadata.json``.
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, sample_id: str | int, suffix: str) -> Path:
        return self.cache_dir / f"sample_{sample_id}_{suffix}.npz"

    @property
    def metadata_path(self) -> Path:
        return self.cache_dir / "metadata.json"

    def exists(self, sample_id: str | int, suffix: str = "vl") -> bool:
        return self._path(sample_id, suffix).exists()

    def save(
        self,
        sample_id: str | int,
        activations: Mapping[int, np.ndarray],
        suffix: str = "vl",
    ) -> Path:
        """Persist ``{layer_idx: array}`` to a compressed ``.npz`` archive."""
        out_path = self._path(sample_id, suffix)
        np.savez_compressed(
            out_path,
            **{f"layer_{layer_idx}": np.asarray(arr) for layer_idx, arr in activations.items()},
        )
        return out_path

    def load(self, sample_id: str | int, suffix: str = "vl") -> dict[int, np.ndarray]:
        """Load ``{layer_idx: array}`` from disk (closes the archive file handle)."""
        p = self._path(sample_id, suffix)
        if not p.exists():
            raise FileNotFoundError(p)
        with np.load(p) as data:
            return {int(k.replace("layer_", "")): np.array(data[k]) for k in data.files}

    def load_or_none(
        self, sample_id: str | int, suffix: str = "vl"
    ) -> dict[int, np.ndarray] | None:
        try:
            return self.load(sample_id, suffix=suffix)
        except FileNotFoundError:
            return None

    def list_sample_ids(self, suffix: str = "vl") -> list[str]:
        """Return sorted sample IDs currently cached for ``suffix``."""
        prefix = "sample_"
        tail = f"_{suffix}.npz"
        ids: list[str] = []
        for path in sorted(self.cache_dir.glob(f"{prefix}*{tail}")):
            name = path.name
            if name.startswith(prefix) and name.endswith(tail):
                ids.append(name[len(prefix) : -len(tail)])
        return ids

    def save_metadata(self, metadata: Any) -> Path:
        """Persist optional JSON metadata alongside cached ``.npz`` files."""
        save_json(metadata, self.metadata_path, quiet=True)
        return self.metadata_path

    def load_metadata(self) -> Any:
        """Load ``metadata.json`` if present, otherwise return ``None``."""
        if not self.metadata_path.exists():
            return None
        return load_json(self.metadata_path)


def load_activation_matrix(
    cache: ActivationCache,
    sample_ids: Sequence[str | int],
    layer: int,
    suffix: str = "vl",
) -> np.ndarray:
    """Stack activations for ``sample_ids`` at ``layer`` into an ``(N, hidden_dim)`` matrix."""
    rows: list[np.ndarray] = []
    for sid in sample_ids:
        acts = cache.load_or_none(sid, suffix=suffix)
        if acts is None:
            raise FileNotFoundError(f"Missing activation: sample_{sid}_{suffix}.npz")
        if layer not in acts:
            raise KeyError(f"Layer {layer} missing in sample_{sid}_{suffix}.npz")
        rows.append(acts[layer])
    return np.stack(rows)


def load_modality_shift_matrix(
    cache: ActivationCache,
    sample_ids: Sequence[str | int],
    layer: int,
    *,
    vl_suffix: str = "vl",
    tt_suffix: str = "tt",
) -> np.ndarray:
    """Compute stacked modality shifts ``VL - TT`` of shape ``(N, hidden_dim)``."""
    vl = load_activation_matrix(cache, sample_ids, layer, suffix=vl_suffix)
    tt = load_activation_matrix(cache, sample_ids, layer, suffix=tt_suffix)
    return vl - tt


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(obj: Any, path: str | Path, *, quiet: bool = False) -> Path:
    """Write ``obj`` as pretty-printed JSON (handling NumPy scalars and arrays)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NumpyEncoder)
    if not quiet:
        print(f"  Saved -> {out}")
    return out


def load_json(path: str | Path) -> Any:
    """Read a JSON file from disk."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(
    arrays: Mapping[str, np.ndarray], path: str | Path, *, quiet: bool = False
) -> Path:
    """Write a dict of named NumPy arrays to a compressed ``.npz`` archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in arrays.items()})
    if not quiet:
        print(f"  Saved -> {out}")
    return out


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load all arrays from an ``.npz`` archive into an in-memory dict."""
    with np.load(path) as data:
        return {k: np.array(data[k]) for k in data.files}
