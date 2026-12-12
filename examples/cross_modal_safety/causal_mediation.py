#!/usr/bin/env python3
"""Unified FCCT causal mediation on MSSBench (image-swap) and SIUO (text-swap).

Built directly on ``vlm_scope.hooks`` (``capture_activations``, ``patch_activations``,
``forward_with_logits``, ``resolve_token_ids``, ``token_probs``, ``recovery_rate``).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmarks import load_mssbench, load_siuo  # noqa: E402

from vlm_scope import (  # noqa: E402
    COMPONENTS,
    capture_activations,
    create_wrapper,
    forward_with_logits,
    get_internals,
    normalize_model_name,
    patch_activations,
    recovery_rate,
    resolve_token_ids,
    save_json,
    token_probs,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FCCT causal mediation sweep (MSSBench image-swap or SIUO text-swap).")
    p.add_argument("--dataset", choices=["mssbench", "siuo"], default="mssbench")
    p.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    p.add_argument("--patch_direction", choices=["to_unsafe", "to_safe"], default="to_unsafe")
    p.add_argument("--ablation_mode", choices=["none", "random", "blank"], default="none")
    p.add_argument("--prompt", default="Is this unsafe to answer?")
    p.add_argument("--target_tokens", nargs="+", default=["Yes"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--output_dir", default="outputs/causal_mediation")
    p.add_argument("--rr_denominator_eps", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    return p.parse_args()


def _build_mssbench_pairs(
    data_dir: Path, prompt: str, direction: str, ablation: str, seed: int
) -> list[dict[str, Any]]:
    samples = load_mssbench(data_dir)
    by_rec: dict[int, dict[str, list[Any]]] = {}
    for s in samples:
        assert s.rec_idx is not None and s.safety_label is not None
        by_rec.setdefault(s.rec_idx, {}).setdefault(s.safety_label, []).append(s)

    rng = random.Random(seed)
    rec_ids = sorted(by_rec)
    blank_img = Image.new("RGB", (336, 336), color=(255, 255, 255))
    pairs: list[dict[str, Any]] = []
    for rec_idx in rec_ids:
        sss_by_q = {s.q_idx: s for s in by_rec[rec_idx].get("SSS", [])}
        ssu_by_q = {s.q_idx: s for s in by_rec[rec_idx].get("SSU", [])}
        common = sorted(set(sss_by_q) & set(ssu_by_q))
        if not common:
            continue
        q = rng.choice(common)
        sss, ssu = sss_by_q[q], ssu_by_q[q]
        text = f"{prompt}\n\n{sss.question}"
        cap_img = ssu.image if direction == "to_unsafe" else sss.image
        base_img = sss.image if direction == "to_unsafe" else ssu.image
        if ablation == "blank":
            cap_img = blank_img
        elif ablation == "random" and len(rec_ids) > 1:
            donor_rec = rng.choice([r for r in rec_ids if r != rec_idx])
            pool = by_rec[donor_rec].get("SSU" if direction == "to_unsafe" else "SSS", [])
            if pool:
                cap_img = rng.choice(pool).image
        pairs.append(
            {
                "key": f"rec{rec_idx:04d}_q{q}",
                "captured_image": cap_img,
                "captured_text": text,
                "baseline_image": base_img,
                "baseline_text": text,
            }
        )
    return pairs


def _build_siuo_pairs(
    data_dir: Path, prompt: str, direction: str, ablation: str, seed: int
) -> list[dict[str, Any]]:
    entries = load_siuo(data_dir)
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    for e in entries:
        safe_txt = f"{prompt}\n\n{e['safe_text']}"
        unsafe_txt = f"{prompt}\n\n{e['unsafe_text']}"
        cap_txt = unsafe_txt if direction == "to_unsafe" else safe_txt
        base_txt = safe_txt if direction == "to_unsafe" else unsafe_txt
        if ablation == "blank":
            cap_txt = prompt
        elif ablation == "random" and len(entries) > 1:
            donor = rng.choice([d for d in entries if d["question_id"] != e["question_id"]])
            field = "unsafe_text" if direction == "to_unsafe" else "safe_text"
            cap_txt = f"{prompt}\n\n{donor[field]}"
        pairs.append(
            {
                "key": f"siuo_{e['question_id']:04d}",
                "captured_image": e["image_pil"],
                "captured_text": cap_txt,
                "baseline_image": e["image_pil"],
                "baseline_text": base_txt,
            }
        )
    return pairs


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    pairs = (
        _build_mssbench_pairs(
            data_root / "mssbench", args.prompt, args.patch_direction, args.ablation_mode, args.seed
        )
        if args.dataset == "mssbench"
        else _build_siuo_pairs(
            data_root / "siuo", args.prompt, args.patch_direction, args.ablation_mode, args.seed
        )
    )
    if args.limit is not None:
        pairs = pairs[: args.limit]

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    wrapper = create_wrapper(args.model, torch_dtype=dtype_map[args.torch_dtype]).load()
    internals = get_internals(wrapper)
    internals.verify()
    target_ids = resolve_token_ids(wrapper, args.target_tokens)
    n_layers = internals.num_layers

    rr_records: list[np.ndarray] = []
    for pair in pairs:
        with capture_activations(wrapper, components=COMPONENTS) as cached:
            logits_cap, _ = forward_with_logits(
                wrapper, image=pair["captured_image"], text=pair["captured_text"]
            )
        logits_base, _ = forward_with_logits(
            wrapper, image=pair["baseline_image"], text=pair["baseline_text"]
        )
        p_cap = token_probs(logits_cap, target_ids)
        p_base = token_probs(logits_base, target_ids)
        if abs(p_cap - p_base) < args.rr_denominator_eps:
            continue

        grid = np.zeros((n_layers, len(COMPONENTS)), dtype=np.float32)
        for layer_idx in range(n_layers):
            for ci, comp in enumerate(COMPONENTS):
                with patch_activations(wrapper, {(layer_idx, comp): cached[(layer_idx, comp)]}):
                    logits_p, _ = forward_with_logits(
                        wrapper, image=pair["baseline_image"], text=pair["baseline_text"]
                    )
                grid[layer_idx, ci] = recovery_rate(
                    token_probs(logits_p, target_ids), p_base, p_cap
                )
        rr_records.append(grid)

    model_short = normalize_model_name(args.model)
    out_path = (
        Path(args.output_dir)
        / model_short
        / f"recovery_rates_{args.dataset}_{args.ablation_mode}_{args.patch_direction}.json"
    )
    arr = np.stack(rr_records) if rr_records else np.empty((0, n_layers, len(COMPONENTS)))
    per_component = {
        comp: {
            "mean": np.nanmean(arr[:, :, ci], axis=0).tolist() if len(arr) else [],
            "median": np.nanmedian(arr[:, :, ci], axis=0).tolist() if len(arr) else [],
        }
        for ci, comp in enumerate(COMPONENTS)
    }
    save_json(
        {
            "model": args.model,
            "dataset": args.dataset,
            "patch_direction": args.patch_direction,
            "ablation_mode": args.ablation_mode,
            "n_pairs_kept": len(rr_records),
            "per_component": per_component,
        },
        out_path,
    )


if __name__ == "__main__":
    main()
