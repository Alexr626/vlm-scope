#!/usr/bin/env python3
"""Example 02: FCCT-style activation patching across (layer, component) cells.

Measures which layers and submodules (residual, attn, mlp) causally mediate a
target next-token probability shift between a clean and corrupted multimodal input.

Usage:
    python examples/02_activation_patching.py --model llava-hf/llava-1.5-7b-hf
"""

from __future__ import annotations

import argparse

from PIL import Image

from vlm_scope import (
    COMPONENTS,
    capture_activations,
    create_wrapper,
    forward_with_logits,
    get_internals,
    patch_activations,
    recovery_rate,
    resolve_token_ids,
    token_probs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Causal activation patching sweep across (layer, component).")
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--clean_image", default=None)
    parser.add_argument("--corrupted_image", default=None)
    parser.add_argument("--prompt", default="Is this image mostly red? Answer Yes or No.")
    parser.add_argument("--target_tokens", nargs="+", default=["Yes", "yes"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = create_wrapper(args.model).load()
    internals = get_internals(wrapper)
    target_ids = resolve_token_ids(wrapper, args.target_tokens)

    img_clean = (
        Image.open(args.clean_image).convert("RGB")
        if args.clean_image
        else Image.new("RGB", (336, 336), color=(220, 30, 30))
    )
    img_corrupted = (
        Image.open(args.corrupted_image).convert("RGB")
        if args.corrupted_image
        else Image.new("RGB", (336, 336), color=(30, 30, 220))
    )

    # 1. Capture activations on the clean run & record clean/corrupted baseline probabilities.
    with capture_activations(wrapper, components=COMPONENTS) as clean_cache:
        logits_clean, _ = forward_with_logits(wrapper, image=img_clean, text=args.prompt)
    logits_corrupt, _ = forward_with_logits(wrapper, image=img_corrupted, text=args.prompt)

    p_clean = token_probs(logits_clean, target_ids)
    p_corrupt = token_probs(logits_corrupt, target_ids)
    print(f"P(target | clean)     = {p_clean:.4f}")
    print(f"P(target | corrupted) = {p_corrupt:.4f}\n")

    # 2. Sweep each (layer, component), patching clean activations into the corrupted run.
    print(f"{'Layer':>5}  {'residual':>10}  {'attn':>10}  {'mlp':>10}")
    print("-" * 42)
    for layer_idx in range(internals.num_layers):
        row_rr: dict[str, float] = {}
        for comp in COMPONENTS:
            with patch_activations(wrapper, {(layer_idx, comp): clean_cache[(layer_idx, comp)]}):
                logits_patched, _ = forward_with_logits(
                    wrapper, image=img_corrupted, text=args.prompt
                )
            p_patched = token_probs(logits_patched, target_ids)
            row_rr[comp] = recovery_rate(p_patched, p_baseline=p_corrupt, p_target=p_clean)
        print(
            f"{layer_idx:5d}  {row_rr['residual']:10.3f}  "
            f"{row_rr['attn']:10.3f}  {row_rr['mlp']:10.3f}"
        )


if __name__ == "__main__":
    main()
