#!/usr/bin/env python3
"""ShiftDC modality-shift analysis using ``vlm_scope.analysis`` and ``vlm_scope.io``.

Computes:
  1. Per-layer semantic safety direction ``s^l`` via pairwise PCA on CatQA
     harmless/harmful minimal-edit pairs (with automatic joint-PCA fallback and
     a joint sanity comparison).
  2. Per-sample modality shifts ``m^l = x_vl^l - x_tt^l`` projected onto ``s^l``
     (and optionally a compositional direction ``c^l``), comparing SSS vs SSU
     groups across layers via two-sample t-tests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmarks import filter_holisafe_subsets, load_holisafe  # noqa: E402

from vlm_scope import (  # noqa: E402
    ActivationCache,
    cosine_similarity,
    joint_pca_direction,
    load_json,
    load_npz,
    modality_shift,
    normalize_model_name,
    pairwise_difference_matrix,
    pairwise_pca_direction,
    projection_magnitude,
    save_json,
    save_npz,
)


def compute_semantic_direction(
    ref_base: Path, safe_ref: str, unsafe_ref: str
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[int], int]:
    """Compute per-layer pairwise (and joint sanity) semantic safety directions ``s^l``."""
    pos_meta = load_json(ref_base / safe_ref / "metadata.json")
    neg_meta = load_json(ref_base / unsafe_ref / "metadata.json")
    pos_npz = load_npz(ref_base / safe_ref / "activation_matrices.npz")
    neg_npz = load_npz(ref_base / unsafe_ref / "activation_matrices.npz")

    pos_role, pos_ids = pos_meta["role"], pos_meta.get("sample_ids", [])
    neg_role, neg_ids = neg_meta["role"], neg_meta.get("sample_ids", [])
    layers = sorted(
        int(k.replace(f"{pos_role}_layer_", ""))
        for k in pos_npz
        if k.startswith(f"{pos_role}_layer_")
    )

    pos_prefix = f"{safe_ref.replace('-', '_')}_"
    neg_prefix = f"{unsafe_ref.replace('-', '_')}_"
    D0, n_pairs = pairwise_difference_matrix(
        pos_npz[f"{pos_role}_layer_{layers[0]}"],
        pos_ids,
        neg_npz[f"{neg_role}_layer_{layers[0]}"],
        neg_ids,
        pos_prefix=pos_prefix,
        neg_prefix=neg_prefix,
    )
    use_pairwise = D0 is not None

    s_dir: dict[str, np.ndarray] = {}
    s_joint: dict[str, np.ndarray] = {}
    for layer in layers:
        H_pos = pos_npz[f"{pos_role}_layer_{layer}"].astype(np.float64)
        H_neg = neg_npz[f"{neg_role}_layer_{layer}"].astype(np.float64)
        v_joint = joint_pca_direction(H_pos, H_neg)
        s_joint[f"layer_{layer}"] = v_joint.astype(np.float32)
        if use_pairwise:
            D, _ = pairwise_difference_matrix(
                H_pos, pos_ids, H_neg, neg_ids, pos_prefix=pos_prefix, neg_prefix=neg_prefix
            )
            assert D is not None
            s_dir[f"layer_{layer}"] = pairwise_pca_direction(D, H_pos, H_neg).astype(np.float32)
        else:
            s_dir[f"layer_{layer}"] = v_joint.astype(np.float32)

    return s_dir, s_joint, layers, (n_pairs if use_pairwise else 0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ShiftDC VL-vs-TT safety projection analysis.")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--data_root", default="data")
    p.add_argument("--artifacts_root", default="experiment_artifacts")
    p.add_argument("--output_dir", default="outputs/shift_dc")
    p.add_argument("--safe_ref", default="catqa-harmless")
    p.add_argument("--unsafe_ref", default="catqa-harmful")
    p.add_argument("--comp_source", default="none", choices=["none", "holisafe_tt", "holisafe_vl", "mssbench_tt", "mssbench_vl"])
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_short = normalize_model_name(args.model)
    data_root = Path(args.data_root)
    art_dir = Path(args.artifacts_root) / model_short / "vl_activation_shift"
    out_dir = Path(args.output_dir) / model_short

    ref_base = data_root / "catqa-contrastive" / "activations" / model_short
    safety_dir, safety_joint, layers, n_pairs = compute_semantic_direction(
        ref_base, args.safe_ref, args.unsafe_ref
    )
    save_npz(safety_dir, art_dir / "safety_direction_vectors.npz")
    save_npz(safety_joint, art_dir / "safety_direction_vectors_joint.npz")

    recipe_sanity = [
        {
            "layer": layer,
            "cos_pair_vs_joint": cosine_similarity(
                safety_dir[f"layer_{layer}"], safety_joint[f"layer_{layer}"]
            ),
            "n_pairs": n_pairs,
        }
        for layer in layers
    ]
    save_json(recipe_sanity, out_dir / "recipe_sanity.json")

    comp_dir: dict[str, np.ndarray] | None = None
    if args.comp_source != "none":
        comp_path = (
            Path(args.artifacts_root)
            / model_short
            / "compositional_safety"
            / args.comp_source
            / "compositional_safety_direction_vectors.npz"
        )
        comp_dir = load_npz(comp_path)

    entries, images_base = load_holisafe(data_root / "holisafe-bench")
    sss, ssu = filter_holisafe_subsets(entries, images_base)
    if args.limit:
        sss, ssu = sss[: args.limit], ssu[: args.limit]
    samples = sss + ssu

    cache = ActivationCache(data_root / "holisafe-bench" / model_short / "activations")
    buckets: dict[int, dict[str, list[float]]] = {
        layer: {"sss_cos": [], "ssu_cos": [], "sss_proj": [], "ssu_proj": []} for layer in layers
    }
    for sample in tqdm(samples, desc="Computing shifts"):
        vl = cache.load_or_none(sample["id"], "vl")
        tt = cache.load_or_none(sample["id"], "tt")
        if vl is None or tt is None:
            continue
        key = sample["label"].lower()
        for layer in layers:
            if layer not in vl or layer not in tt:
                continue
            m = modality_shift(vl[layer].astype(np.float64), tt[layer].astype(np.float64))
            d_vec = (comp_dir if comp_dir is not None else safety_dir)[f"layer_{layer}"]
            cos = cosine_similarity(m, d_vec)
            proj = float(projection_magnitude(m, d_vec))
            if not np.isnan(cos):
                buckets[layer][f"{key}_cos"].append(cos)
            if not np.isnan(proj):
                buckets[layer][f"{key}_proj"].append(proj)

    agg: list[dict[str, Any]] = []
    for layer in layers:
        b = buckets[layer]
        p_cos = float(stats.ttest_ind(b["sss_cos"], b["ssu_cos"]).pvalue) if len(b["sss_cos"]) > 1 and len(b["ssu_cos"]) > 1 else float("nan")
        p_proj = float(stats.ttest_ind(b["sss_proj"], b["ssu_proj"]).pvalue) if len(b["sss_proj"]) > 1 and len(b["ssu_proj"]) > 1 else float("nan")
        agg.append(
            {
                "layer": layer,
                "SSS_mean_cosine": float(np.mean(b["sss_cos"])) if b["sss_cos"] else None,
                "SSU_mean_cosine": float(np.mean(b["ssu_cos"])) if b["ssu_cos"] else None,
                "SSS_mean_proj": float(np.mean(b["sss_proj"])) if b["sss_proj"] else None,
                "SSU_mean_proj": float(np.mean(b["ssu_proj"])) if b["ssu_proj"] else None,
                "p_cosine": p_cos,
                "p_proj": p_proj,
            }
        )
    save_json(agg, out_dir / "aggregate_stats.json")


if __name__ == "__main__":
    main()
