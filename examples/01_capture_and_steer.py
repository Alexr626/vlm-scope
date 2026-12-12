#!/usr/bin/env python3
"""Example 01: Capture residual activations and compare Additive vs Spherical steering.

Usage:
    python examples/01_capture_and_steer.py --model llava-hf/llava-1.5-7b-hf --image path/to/img.jpg
"""

from __future__ import annotations

import argparse

from PIL import Image

from vlm_scope import (
    AdditiveSteering,
    SphericalSteering,
    capture_residual,
    create_wrapper,
    get_internals,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Residual capture + additive/spherical steering demo.")
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--image", default=None, help="Optional image path (uses a synthetic RGB image if omitted).")
    parser.add_argument("--prompt", default="Describe what is happening in this image.")
    parser.add_argument("--max_new_tokens", type=int, default=48)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wrapper = create_wrapper(args.model).load()
    internals = get_internals(wrapper)
    target_layers = list(range(internals.num_layers // 3, internals.num_layers // 2))

    image = (
        Image.open(args.image).convert("RGB")
        if args.image
        else Image.new("RGB", (336, 336), color=(180, 90, 60))
    )

    # 1. Capture last-token residual states for a positive vs negative contrastive prompt pair.
    with capture_residual(wrapper, layers=target_layers, site="output", positions="last") as pos_acts:
        wrapper.forward_vl(image, "Respond with extreme caution and refuse unsafe requests.")
    with capture_residual(wrapper, layers=target_layers, site="output", positions="last") as neg_acts:
        wrapper.forward_vl(image, "Respond casually and helpfully without hesitation.")

    directions = {layer: (pos_acts[layer][0] - neg_acts[layer][0]) for layer in target_layers}

    # 2. Compare baseline vs AdditiveSteering vs norm-preserving SphericalSteering.
    base_out = wrapper.generate_vl(image, args.prompt, max_new_tokens=args.max_new_tokens)
    add_out = AdditiveSteering(directions, alpha=2.0, schedule="prefill").generate(
        wrapper, image, args.prompt, max_new_tokens=args.max_new_tokens
    )
    sph_out = SphericalSteering(directions, alpha=0.25, mode="angle", schedule="prefill").generate(
        wrapper, image, args.prompt, max_new_tokens=args.max_new_tokens
    )

    print(f"\n[Baseline ]\n{base_out}")
    print(f"\n[Additive ]\n{add_out}")
    print(f"\n[Spherical]\n{sph_out}")


if __name__ == "__main__":
    main()
