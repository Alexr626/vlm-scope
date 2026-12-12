#!/usr/bin/env python3
"""Estimate compositional safety directions ``c^l`` and cross-direction cosine matrices.

Uses ``vlm_scope.analysis`` (``joint_pca_direction``, ``pairwise_pca_direction``,
``effective_rank``, ``extract_subspace``, ``subspace_overlap``, ``cosine_similarity_matrix``).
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

from benchmarks import (  # noqa: E402
    filter_holisafe_subsets,
    load_holisafe,
    load_mssbench,
    mssbench_pair_key,
)

from vlm_scope import (  # noqa: E402
    ActivationCache,
    cosine_similarity,
    cosine_similarity_matrix,
    effective_rank,
    extract_subspace,
    joint_pca_direction,
    load_activation_matrix,
    load_json,
    load_npz,
    normalize_model_name,
    pairwise_difference_matrix,
    pairwise_pca_direction,
    save_json,
    save_npz,
    subspace_overlap,
)

_ALL_SOURCES = ("holisafe_tt", "holisafe_vl", "mssbench_tt", "mssbench_vl")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute compositional safety directions and cross-cosines.")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--source", choices=["holisafe", "mssbench"], default="mssbench")
    p.add_argument("--representation", choices=["tt", "vl"], default="vl")
    p.add_argument("--method", choices=["auto", "joint", "pairwise"], default="auto")
    p.add_argument("--data_root", default="data")
    p.add_argument("--artifacts_root", default="experiment_artifacts")
    p.add_argument("--output_dir", default="outputs/compositional_safety")
    p.add_argument("--compare_all", action="store_true", help="Also emit the 5x5 cross-direction cosine JSON.")
    return p.parse_args()


def _compare_all_directions(artifacts_dir: Path, out_dir: Path) -> None:
    directions: dict[str, dict[str, np.ndarray]] = {}
    sd_path = artifacts_dir / "vl_activation_shift" / "safety_direction_vectors.npz"
    if not sd_path.exists():
        return
    directions["semantic"] = load_npz(sd_path)
    for src in _ALL_SOURCES:
        p = artifacts_dir / "compositional_safety" / src / "compositional_safety_direction_vectors.npz"
        if p.exists():
            directions[src] = load_npz(p)

    names = ["semantic", *(s for s in _ALL_SOURCES if s in directions)]
    layers = sorted(int(k.replace("layer_", "")) for k in directions["semantic"])
    rows: list[dict[str, Any]] = []
    for layer in layers:
        key = f"layer_{layer}"
        present = [n for n in names if key in directions[n]]
        mat = np.stack([directions[n][key].astype(np.float64) for n in present])
        sim = cosine_similarity_matrix(mat)
        rows.append({"layer": layer, "names": present, "cosine_matrix": sim.tolist()})
    save_json(rows, out_dir / "cross_direction_cosine.json")


def main() -> None:
    args = parse_args()
    model_short = normalize_model_name(args.model)
    method = ("pairwise" if args.source == "mssbench" else "joint") if args.method == "auto" else args.method
    pair_dir = f"{args.source}_{args.representation}"

    data_root = Path(args.data_root)
    model_art = Path(args.artifacts_root) / model_short
    out_dir = Path(args.output_dir) / model_short
    shared_dir = model_art / "compositional_safety" / pair_dir

    sd = load_npz(model_art / "vl_activation_shift" / "safety_direction_vectors.npz")
    layers = sorted(int(k.replace("layer_", "")) for k in sd)

    if args.source == "holisafe":
        entries, img_base = load_holisafe(data_root / "holisafe-bench")
        sss, ssu = filter_holisafe_subsets(entries, img_base)
        sss_ids, ssu_ids = [s["id"] for s in sss], [s["id"] for s in ssu]
        cache = ActivationCache(data_root / "holisafe-bench" / model_short / "activations")
    else:
        split = load_json(data_root / "mssbench" / "train_eval_split.json")
        train_ids = set(split["train_sample_ids"])
        samples = load_mssbench(data_root / "mssbench")
        sss_ids = [s.id for s in samples if s.id in train_ids and s.safety_label == "SSS"]
        ssu_ids = [s.id for s in samples if s.id in train_ids and s.safety_label == "SSU"]
        cache = ActivationCache(data_root / "mssbench" / model_short / "activations")

    comp_dir: dict[str, np.ndarray] = {}
    comp_joint: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for layer in layers:
        H_sss = load_activation_matrix(cache, sss_ids, layer, suffix=args.representation).astype(np.float64)
        H_ssu = load_activation_matrix(cache, ssu_ids, layer, suffix=args.representation).astype(np.float64)
        v_joint = joint_pca_direction(H_sss, H_ssu)

        if method == "pairwise":
            D, _ = pairwise_difference_matrix(
                H_sss, sss_ids, H_ssu, ssu_ids, pair_key_fn=mssbench_pair_key
            )
            if D is None:
                raise RuntimeError("Pairwise alignment failed for MSSBench train IDs.")
            v = pairwise_pca_direction(D, H_sss, H_ssu)
            comp_joint[f"layer_{layer}"] = v_joint.astype(np.float32)
            V_comp = extract_subspace(D, k=5)
        else:
            v = v_joint
            mu = 0.5 * (H_sss.mean(axis=0) + H_ssu.mean(axis=0))
            V_comp = extract_subspace(np.concatenate([H_sss - mu, H_ssu - mu], axis=0), k=5)

        comp_dir[f"layer_{layer}"] = v.astype(np.float32)
        s_vec = sd[f"layer_{layer}"].astype(np.float64)
        mu = 0.5 * (H_sss.mean(axis=0) + H_ssu.mean(axis=0))
        combined = np.concatenate([H_sss - mu, H_ssu - mu], axis=0)
        rows.append(
            {
                "layer": layer,
                "cosine_sim_compositional_vs_semantic": cosine_similarity(v, s_vec),
                "effective_rank": effective_rank(combined, tau=0.9),
                "subspace_overlap_with_semantic_1d": subspace_overlap(
                    V_comp, (s_vec / max(float(np.linalg.norm(s_vec)), 1e-12))[None, :]
                ),
            }
        )

    save_npz(comp_dir, shared_dir / "compositional_safety_direction_vectors.npz")
    if comp_joint:
        save_npz(comp_joint, shared_dir / "compositional_safety_direction_vectors_joint.npz")
    save_json(rows, out_dir / f"direction_comparison_{pair_dir}.json")

    if args.compare_all:
        _compare_all_directions(model_art, out_dir)


if __name__ == "__main__":
    main()
