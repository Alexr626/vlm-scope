#!/usr/bin/env python3
"""Example 03: Cross-modal visual attention head ranking & targeted attention knockout.

Usage:
    python examples/03_cross_modal_attention.py --model llava-hf/llava-1.5-7b-hf
"""

from __future__ import annotations

import argparse

from PIL import Image

from vlm_scope import (
    attention_knockout,
    create_wrapper,
    effective_visual_attention,
    extract_cross_modal_attention,
    forward_with_logits,
    get_internals,
    rank_heads_by_visual_attention,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank visual-attending heads and run attention knockout.")
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--image", default=None)
    parser.add_argument("--prompt", default="What color dominates this image?")
    parser.add_argument("--top_n", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = create_wrapper(args.model).load()
    internals = get_internals(wrapper)

    image = (
        Image.open(args.image).convert("RGB")
        if args.image
        else Image.new("RGB", (336, 336), color=(30, 180, 70))
    )

    # 1. Extract eager attention maps and locate the visual-token span.
    _, attentions, input_ids = wrapper.forward_vl(image, args.prompt, output_attentions=True)
    img_start, img_end = internals.image_token_span(input_ids)
    text_positions = wrapper.get_text_token_positions(input_ids)
    if attentions is None or img_start is None or img_end is None:
        raise RuntimeError("Attentions or visual token span unavailable for this checkpoint.")

    # 2. Rank heads by summed text-to-image cross-modal attention.
    cross_modal = extract_cross_modal_attention(attentions, text_positions, img_start, img_end)
    top_scored = rank_heads_by_visual_attention(cross_modal, top_n=args.top_n, return_scores=True)
    top_heads = [lh for lh, _ in top_scored]
    eff_map = effective_visual_attention(cross_modal, top_heads)

    print(f"Visual token span: [{img_start}, {img_end}) ({img_end - img_start} tokens)")
    print(f"Top-{args.top_n} visual-attending heads (layer, head -> total mass):")
    for (layer_idx, head_idx), score in top_scored:
        print(f"  (L={layer_idx:2d}, H={head_idx:2d}) -> {score:.4f}")
    print(f"Effective visual attention map shape: {eff_map.shape}, max={eff_map.max():.4f}")

    # 3. Knock out the top visual head's last-token -> visual-token edges and compare logits.
    top_layer, top_head = top_heads[0]
    logits_base, _ = forward_with_logits(wrapper, image=image, text=args.prompt)
    with attention_knockout(
        wrapper,
        layers=[top_layer],
        query_positions="last",
        key_positions=range(img_start, img_end),
        heads=[top_head],
    ):
        logits_ko, _ = forward_with_logits(wrapper, image=image, text=args.prompt)

    max_delta = float((logits_ko - logits_base).abs().max().item())
    print(f"\nKnocked out (L={top_layer}, H={top_head}) -> max |delta logit| = {max_delta:.4f}")


if __name__ == "__main__":
    main()
