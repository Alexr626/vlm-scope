"""Tests for ModelInternals dual-layout resolution, token spans, and model registry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from conftest import (
    BOS_TOKEN_ID,
    HEAD_DIM,
    HIDDEN_DIM,
    IMAGE_TOKEN_ID,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    VISION_END_ID,
    VISION_START_ID,
)
from vlm_scope.models import (
    InternVL2Wrapper,
    LLaVAWrapper,
    Qwen2VLWrapper,
    create_wrapper,
    get_internals,
    normalize_model_name,
)
from vlm_scope.models.llava import pad_image_to_square


def test_dual_layout_resolution(dual_layout_shells):
    for name, shell in dual_layout_shells.items():
        internals = get_internals(shell)
        internals.verify()

        assert internals.num_layers == NUM_LAYERS, name
        assert len(internals.layers) == NUM_LAYERS, name
        assert internals.hidden_dim == HIDDEN_DIM, name
        assert internals.num_heads == NUM_HEADS, name
        assert internals.num_kv_heads == NUM_KV_HEADS, name
        assert internals.head_dim == HEAD_DIM, name
        assert internals.rotary_emb is not None, name

        for i in range(NUM_LAYERS):
            w_in, eps_in = internals.rmsnorm_params(i, site="input")
            w_post, eps_post = internals.rmsnorm_params(i, site="post_attention")
            assert w_in.shape == (HIDDEN_DIM,)
            assert w_post.shape == (HIDDEN_DIM,)
            assert eps_in == pytest.approx(1e-6)
            assert eps_post == pytest.approx(1e-6)

            q_proj, k_proj = internals.qk_proj(i)
            assert q_proj.out_features == NUM_HEADS * HEAD_DIM
            assert k_proj.out_features == NUM_KV_HEADS * HEAD_DIM


def test_image_token_span_and_bos_position(dual_layout_shells):
    llava_internals = get_internals(dual_layout_shells["llava_v452"])
    # Single placeholder -> expanded via vision_config (28 // 14)^2 = 4 tokens
    ids_single = torch.tensor([[BOS_TOKEN_ID, 7, IMAGE_TOKEN_ID, 8, 9]])
    assert llava_internals.image_token_span(ids_single) == (2, 6)
    assert llava_internals.bos_position(ids_single) == 0

    # Pre-expanded (transformers >= 4.45) -> 4 repeated IMAGE_TOKEN_IDs
    ids_expanded = torch.tensor(
        [[BOS_TOKEN_ID, 7, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 8]]
    )
    assert llava_internals.image_token_span(ids_expanded) == (2, 6)

    qwen_internals = get_internals(dual_layout_shells["qwen2_v452"])
    ids_qwen = torch.tensor([[BOS_TOKEN_ID, VISION_START_ID, 20, 21, 22, VISION_END_ID, 10]])
    assert qwen_internals.image_token_span(ids_qwen) == (2, 5)
    assert qwen_internals.bos_position(ids_qwen) == 0


def test_llava_wrapper_token_span_both_regimes():
    wrapper = LLaVAWrapper("llava-hf/llava-1.5-7b-hf")
    wrapper.model = SimpleNamespace(
        config=SimpleNamespace(
            image_token_index=32000,
            text_config=SimpleNamespace(num_hidden_layers=32, hidden_size=4096, num_attention_heads=32),
            vision_config=SimpleNamespace(image_size=336, patch_size=14),
        )
    )
    wrapper._num_image_tokens_cfg = 4

    # Single placeholder (pre-4.45)
    ids_single = torch.tensor([[1, 5, 32000, 9, 10]])
    assert wrapper.get_image_token_span(ids_single) == (2, 6)
    assert wrapper.get_text_token_positions(ids_single) == [0, 1, 6, 7]

    # Pre-expanded (4.45+)
    ids_exp = torch.tensor([[1, 5, 32000, 32000, 32000, 32000, 9, 10]])
    assert wrapper.get_image_token_span(ids_exp) == (2, 6)
    assert wrapper.get_text_token_positions(ids_exp) == [0, 1, 6, 7]


def test_pad_image_to_square():
    rect = Image.new("RGB", (40, 20), color=(255, 0, 0))
    sq = pad_image_to_square(rect)
    assert sq.size == (40, 40)
    # Center preserves original red pixel; top edge uses CLIP mean fill.
    assert sq.getpixel((20, 20)) == (255, 0, 0)
    assert sq.getpixel((0, 0)) == (123, 117, 104)


def test_registry_and_normalization():
    assert normalize_model_name("llava-hf/llava-1.5-7b-hf") == "llava-1.5-7b-hf"
    assert normalize_model_name("OpenGVLab/InternVL2_5-8B-MPO") == "internvl2.5-8b-mpo"
    assert normalize_model_name("Qwen/Qwen2.5-VL-7B-Instruct") == "qwen2.5-vl-7b-instruct"

    assert isinstance(create_wrapper("llava-hf/llava-1.5-7b-hf"), LLaVAWrapper)
    assert isinstance(create_wrapper("Qwen/Qwen2.5-VL-7B-Instruct"), Qwen2VLWrapper)
    assert isinstance(create_wrapper("OpenGVLab/InternVL2-8B"), InternVL2Wrapper)

    with pytest.raises(ValueError, match="Unknown model"):
        create_wrapper("unknown/not-a-vlm")
