#!/usr/bin/env python3
"""Opt-in end-to-end GPU smoke test on a real HuggingFace VLM checkpoint.

Usage:
    python scripts/gpu_smoke_test.py --model llava-hf/llava-1.5-7b-hf
    python scripts/gpu_smoke_test.py --model Qwen/Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from vlm_scope import (
    AdditiveSteering,
    SphericalSteering,
    attention_knockout,
    capture_activations,
    capture_residual,
    create_wrapper,
    forward_with_logits,
    get_internals,
    patch_activations,
    resolve_token_ids,
    token_probs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-VLM GPU smoke test for vlm_scope.")
    parser.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--max_new_tokens", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[1/6] Loading wrapper: {args.model}")
    wrapper = create_wrapper(args.model).load()

    print("[2/6] Verifying ModelInternals layout ...")
    internals = get_internals(wrapper)
    internals.verify()
    mid_layer = internals.num_layers // 2
    print(
        f"      layers={internals.num_layers}, hidden_dim={internals.hidden_dim}, "
        f"heads={internals.num_heads}, kv_heads={internals.num_kv_heads}, "
        f"head_dim={internals.head_dim}"
    )

    img_a = Image.new("RGB", (224, 224), color=(220, 40, 40))
    img_b = Image.new("RGB", (224, 224), color=(40, 40, 220))
    prompt = "What color is this image? Answer briefly."

    print("[3/6] Capturing residual stream (input / normed / output) ...")
    with (
        capture_residual(wrapper, layers=[mid_layer], site="input") as c_in,
        capture_residual(wrapper, layers=[mid_layer], site="normed") as c_norm,
        capture_residual(wrapper, layers=[mid_layer], site="output") as c_out,
    ):
        _, _, input_ids = wrapper.forward_vl(img_a, prompt)
    assert c_in[mid_layer].shape[-1] == internals.hidden_dim
    assert c_norm[mid_layer].shape[-1] == internals.hidden_dim
    assert c_out[mid_layer].shape[-1] == internals.hidden_dim

    print("[4/6] Running activation capture + patching across (residual, attn, mlp) ...")
    yes_ids = resolve_token_ids(wrapper, ["Red", "red"])
    with capture_activations(wrapper, layers=[mid_layer]) as cached:
        logits_a, _ = forward_with_logits(wrapper, image=img_a, text=prompt)
    with patch_activations(wrapper, {(mid_layer, "residual"): cached[(mid_layer, "residual")]}):
        logits_patched, _ = forward_with_logits(wrapper, image=img_b, text=prompt)
    print(
        f"      P(red|img_a)={token_probs(logits_a, yes_ids):.4f}, "
        f"P(red|img_b patched)={token_probs(logits_patched, yes_ids):.4f}"
    )

    print("[5/6] Running attention_knockout on visual token span ...")
    img_start, img_end = internals.image_token_span(input_ids)
    if img_start is not None and img_end is not None:
        with attention_knockout(
            wrapper,
            layers=[mid_layer],
            query_positions="last",
            key_positions=range(img_start, img_end),
        ):
            logits_ko, _ = forward_with_logits(wrapper, image=img_a, text=prompt)
        assert not torch.allclose(logits_ko, logits_a)
        print(f"      knocked out visual span [{img_start}, {img_end}) at layer {mid_layer}")
    else:
        print("      skipped visual-span knockout (no span detected)")

    print("[6/6] Running AdditiveSteering and SphericalSteering generations ...")
    rand_dir = torch.randn(internals.hidden_dim)
    base_txt = wrapper.generate_vl(img_a, prompt, max_new_tokens=args.max_new_tokens)
    add_txt = AdditiveSteering({mid_layer: rand_dir}, alpha=1.0).generate(
        wrapper, img_a, prompt, max_new_tokens=args.max_new_tokens
    )
    sph_txt = SphericalSteering({mid_layer: rand_dir}, alpha=0.2).generate(
        wrapper, img_a, prompt, max_new_tokens=args.max_new_tokens
    )
    print(f"      baseline : {base_txt!r}")
    print(f"      additive : {add_txt!r}")
    print(f"      spherical: {sph_txt!r}")
    print("\nGPU smoke test PASSED.")


if __name__ == "__main__":
    main()
