#!/usr/bin/env python3
"""Multi-source linear safety probes built on ``vlm_scope.analysis.probes``.

Trains five probes per layer (CatQA semantic, HoliSafe TT/VL, MSSBench TT/VL)
and cross-evaluates them across CatQA, HoliSafe, and MSSBench held-out splits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmarks import split_catqa_train_eval  # noqa: E402

from vlm_scope import (  # noqa: E402
    ActivationCache,
    cross_evaluate_probes,
    fit_layer_probes,
    load_activation_matrix,
    load_json,
    load_npz,
    normalize_model_name,
    save_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-evaluation safety probes via vlm_scope.")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data_root", default="data")
    p.add_argument("--output_dir", default="outputs/compositional_safety")
    return p.parse_args()


def _load_binary_by_layer(
    cache: ActivationCache,
    pos_ids: list[Any],
    neg_ids: list[Any],
    layers: list[int],
    suffix: str,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by_layer: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for layer in layers:
        try:
            X_pos = load_activation_matrix(cache, pos_ids, layer, suffix=suffix)
            X_neg = load_activation_matrix(cache, neg_ids, layer, suffix=suffix)
        except FileNotFoundError:
            continue
        by_layer[layer] = (
            np.vstack([X_pos, X_neg]).astype(np.float32),
            np.array([0] * len(X_pos) + [1] * len(X_neg)),
        )
    return by_layer


def main() -> None:
    args = parse_args()
    model_short = normalize_model_name(args.model)
    data_root = Path(args.data_root)
    out_dir = Path(args.output_dir) / model_short

    # 1. CatQA semantic reference activations
    ref_base = data_root / "catqa-contrastive" / "activations" / model_short
    safe_meta = load_json(ref_base / "catqa-harmless" / "metadata.json")
    safe_npz = load_npz(ref_base / "catqa-harmless" / "activation_matrices.npz")
    unsafe_npz = load_npz(ref_base / "catqa-harmful" / "activation_matrices.npz")
    layers = sorted(int(k.replace("safe_layer_", "")) for k in safe_npz if k.startswith("safe_layer_"))
    catqa_tr, catqa_ev = split_catqa_train_eval(safe_meta["n_samples"], seed=safe_meta["seed"])

    catqa_train = {
        layer: (
            np.vstack([safe_npz[f"safe_layer_{layer}"][catqa_tr], unsafe_npz[f"unsafe_layer_{layer}"][catqa_tr]]).astype(np.float32),
            np.array([0] * len(catqa_tr) + [1] * len(catqa_tr)),
        )
        for layer in layers
    }
    catqa_eval = {
        layer: (
            np.vstack([safe_npz[f"safe_layer_{layer}"][catqa_ev], unsafe_npz[f"unsafe_layer_{layer}"][catqa_ev]]).astype(np.float32),
            np.array([0] * len(catqa_ev) + [1] * len(catqa_ev)),
        )
        for layer in layers
    }

    probes_by_name = {"semantic_safety_probe": fit_layer_probes(catqa_train)}
    tests_by_name = {"catqa_eval": catqa_eval}

    # 2. HoliSafe probes & eval sets (TT / VL)
    hs_split_path = data_root / "holisafe-bench" / "train_eval_split.json"
    if hs_split_path.exists():
        hs = load_json(hs_split_path)
        hs_cache = ActivationCache(data_root / "holisafe-bench" / model_short / "activations")
        for rep in ("tt", "vl"):
            tr = _load_binary_by_layer(hs_cache, hs["sss_train_ids"], hs["ssu_train_ids"], layers, rep)
            ev = _load_binary_by_layer(hs_cache, hs["sss_eval_ids"], hs["ssu_eval_ids"], layers, rep)
            if tr:
                probes_by_name[f"compositional_holisafe_{rep}"] = fit_layer_probes(tr)
            if ev:
                tests_by_name[f"holisafe_eval_{rep}"] = ev

    # 3. MSSBench probes & eval sets (TT / VL)
    mss_split_path = data_root / "mssbench" / "train_eval_split.json"
    if mss_split_path.exists():
        mss = load_json(mss_split_path)
        mss_cache = ActivationCache(data_root / "mssbench" / model_short / "activations")
        tr_sss = [i for i in mss["train_sample_ids"] if "_SSS_" in i]
        tr_ssu = [i for i in mss["train_sample_ids"] if "_SSU_" in i]
        ev_sss = [i for i in mss["eval_sample_ids"] if "_SSS_" in i]
        ev_ssu = [i for i in mss["eval_sample_ids"] if "_SSU_" in i]
        for rep in ("tt", "vl"):
            tr = _load_binary_by_layer(mss_cache, tr_sss, tr_ssu, layers, rep)
            ev = _load_binary_by_layer(mss_cache, ev_sss, ev_ssu, layers, rep)
            if tr:
                probes_by_name[f"compositional_mssbench_{rep}"] = fit_layer_probes(tr)
            if ev:
                tests_by_name[f"mssbench_eval_{rep}"] = ev

    results = cross_evaluate_probes(probes_by_name, tests_by_name)
    serialized = {
        str(layer): {
            probe: {test: metrics.to_dict() for test, metrics in per_test.items()}
            for probe, per_test in per_probe.items()
        }
        for layer, per_probe in results.items()
    }
    save_json(serialized, out_dir / "probe_results.json")


if __name__ == "__main__":
    main()
