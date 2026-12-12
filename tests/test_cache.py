"""Tests for ActivationCache, matrix loaders, and JSON/NPZ I/O helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vlm_scope.io import (
    ActivationCache,
    get_last_token_activations,
    load_activation_matrix,
    load_json,
    load_modality_shift_matrix,
    load_npz,
    save_json,
    save_npz,
)


def test_activation_cache_roundtrip_and_matrices(tmp_path):
    cache = ActivationCache(tmp_path / "acts")

    for idx in range(3):
        vl = {0: np.full(8, float(idx + 1), dtype=np.float32), 1: np.full(8, float(idx * 2), dtype=np.float32)}
        tt = {0: np.full(8, 0.5, dtype=np.float32), 1: np.full(8, 1.0, dtype=np.float32)}
        cache.save(f"s{idx}", vl, suffix="vl")
        cache.save(f"s{idx}", tt, suffix="tt")

    assert cache.exists("s0", suffix="vl")
    assert not cache.exists("missing", suffix="vl")
    assert cache.load_or_none("missing", suffix="vl") is None
    assert cache.list_sample_ids("vl") == ["s0", "s1", "s2"]

    loaded = cache.load("s1", suffix="vl")
    assert np.allclose(loaded[0], np.full(8, 2.0, dtype=np.float32))

    # Optional metadata persistence
    assert cache.load_metadata() is None
    cache.save_metadata({"model": "tiny-vlm", "n_samples": 3})
    assert cache.load_metadata() == {"model": "tiny-vlm", "n_samples": 3}

    # Matrix loading & modality shift
    mat_vl = load_activation_matrix(cache, ["s0", "s1", "s2"], layer=0, suffix="vl")
    assert mat_vl.shape == (3, 8)
    assert np.allclose(mat_vl[:, 0], [1.0, 2.0, 3.0])

    shift = load_modality_shift_matrix(cache, ["s0", "s1", "s2"], layer=0)
    assert np.allclose(shift[:, 0], [0.5, 1.5, 2.5])

    with pytest.raises(FileNotFoundError):
        load_activation_matrix(cache, ["does_not_exist"], layer=0, suffix="vl")


def test_get_last_token_activations_and_io_helpers(tmp_path):
    hidden = (torch.arange(2 * 4, dtype=torch.float32).view(1, 2, 4), torch.ones(1, 2, 4))
    acts = get_last_token_activations(hidden)
    assert set(acts.keys()) == {0, 1}
    assert np.allclose(acts[0], [4.0, 5.0, 6.0, 7.0])
    assert acts[0].dtype == np.float32

    json_path = tmp_path / "sub" / "out.json"
    save_json({"i": np.int64(7), "f": np.float32(1.5), "a": np.array([1, 2])}, json_path, quiet=True)
    assert load_json(json_path) == {"i": 7, "f": 1.5, "a": [1, 2]}

    npz_path = tmp_path / "sub" / "arrs.npz"
    save_npz({"layer_0": np.ones(4, dtype=np.float32)}, npz_path, quiet=True)
    loaded = load_npz(npz_path)
    assert np.allclose(loaded["layer_0"], np.ones(4, dtype=np.float32))
