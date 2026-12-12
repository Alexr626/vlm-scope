"""Tiny deterministic PyTorch VLM fixtures for fast CPU-only unit tests."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from vlm_scope.models.base import VLMWrapperBase

HIDDEN_DIM = 16
NUM_LAYERS = 3
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = HIDDEN_DIM // NUM_HEADS
VOCAB_SIZE = 64
BOS_TOKEN_ID = 1
IMAGE_TOKEN_ID = 2
VISION_START_ID = 3
VISION_END_ID = 4


class TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.variance_epsilon)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class TinyRotaryEmb(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TinySelfAttention(nn.Module):
    """Minimal GQA self-attention supporting additive 4D attention masks."""

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        num_heads: int = NUM_HEADS,
        num_kv_heads: int = NUM_KV_HEADS,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = hidden_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(hidden_states)
            .view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        repeat = self.num_heads // self.num_key_value_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = scores + attention_mask.to(dtype=scores.dtype, device=scores.device)
        elif seq_len > 1:
            causal = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device),
                diagonal=1,
            )
            scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)

        attn_weights = F.softmax(scores.float(), dim=-1).to(dtype=hidden_states.dtype)
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        out = self.o_proj(context)
        return out, (attn_weights if output_attentions else None)


class TinyMLP(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        inter = hidden_dim * 2
        self.gate_proj = nn.Linear(hidden_dim, inter, bias=False)
        self.up_proj = nn.Linear(hidden_dim, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        *,
        tuple_output: bool = True,
        internlm_names: bool = False,
    ) -> None:
        super().__init__()
        self.tuple_output = tuple_output
        self._internlm_names = internlm_names
        attn = TinySelfAttention(hidden_dim)
        mlp = TinyMLP(hidden_dim)
        ln1 = TinyRMSNorm(hidden_dim)
        ln2 = TinyRMSNorm(hidden_dim)
        if internlm_names:
            self.attention = attn
            self.feed_forward = mlp
            self.attention_norm = ln1
            self.ffn_norm = ln2
        else:
            self.self_attn = attn
            self.mlp = mlp
            self.input_layernorm = ln1
            self.post_attention_layernorm = ln2

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> Any:
        ln1 = self.attention_norm if self._internlm_names else self.input_layernorm
        ln2 = self.ffn_norm if self._internlm_names else self.post_attention_layernorm
        attn = self.attention if self._internlm_names else self.self_attn
        mlp = self.feed_forward if self._internlm_names else self.mlp

        normed = ln1(hidden_states)
        attn_out, attn_weights = attn(
            normed, attention_mask=attention_mask, output_attentions=output_attentions
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + mlp(ln2(hidden_states))
        if self.tuple_output:
            if output_attentions:
                return (hidden_states, attn_weights)
            return (hidden_states,)
        return hidden_states


class TinyDecoderBody(nn.Module):
    def __init__(
        self,
        num_layers: int = NUM_LAYERS,
        hidden_dim: int = HIDDEN_DIM,
        vocab_size: int = VOCAB_SIZE,
        *,
        tuple_output: bool = True,
        internlm_names: bool = False,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                TinyDecoderLayer(
                    hidden_dim,
                    tuple_output=tuple_output,
                    internlm_names=internlm_names,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = TinyRMSNorm(hidden_dim)
        self.rotary_emb = TinyRotaryEmb()

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
    ) -> SimpleNamespace:
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        all_hidden = [hidden] if output_hidden_states else None
        all_attns = [] if output_attentions else None

        for layer in self.layers:
            out = layer(
                hidden,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
            )
            if isinstance(out, tuple):
                hidden = out[0]
                if output_attentions and len(out) > 1:
                    all_attns.append(out[1])  # type: ignore[union-attr]
            else:
                hidden = out
            if output_hidden_states:
                all_hidden.append(hidden)  # type: ignore[union-attr]

        hidden = self.norm(hidden)
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=tuple(all_hidden) if all_hidden is not None else None,
            attentions=tuple(all_attns) if all_attns is not None else None,
        )


def _make_text_config() -> SimpleNamespace:
    return SimpleNamespace(
        num_hidden_layers=NUM_LAYERS,
        hidden_size=HIDDEN_DIM,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB_SIZE,
        bos_token_id=BOS_TOKEN_ID,
    )


class TinyCausalLM(nn.Module):
    """Minimal causal LM with ``forward`` and prefill+decode ``generate``."""

    def __init__(
        self,
        *,
        tuple_output: bool = True,
        internlm_names: bool = False,
        use_output_head_name: bool = False,
    ) -> None:
        super().__init__()
        self.config = _make_text_config()
        self.model = TinyDecoderBody(
            tuple_output=tuple_output, internlm_names=internlm_names
        )
        head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        if use_output_head_name:
            self.output = head
        else:
            self.lm_head = head

    def _head(self) -> nn.Module:
        return self.output if hasattr(self, "output") else self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        body_out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        logits = self._head()(body_out.last_hidden_state)
        return SimpleNamespace(
            logits=logits,
            hidden_states=body_out.hidden_states,
            attentions=body_out.attentions,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 3,
        **_kwargs: Any,
    ) -> torch.Tensor:
        """Greedy generation: 1 prefill pass (T tokens) + K 1-token decode passes."""
        out = self.forward(input_ids=input_ids, use_cache=True)
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            step_out = self.forward(input_ids=next_tok, use_cache=True)
            next_tok = step_out.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)


# ── Dual-layout synthetic VLM shells ──────────────────────────────────────────


class _LLaVAOldShell(nn.Module):
    """transformers <4.45 layout: model.language_model.model.layers + language_model.lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = TinyCausalLM(tuple_output=True)
        self.config = SimpleNamespace(
            text_config=_make_text_config(),
            vision_config=SimpleNamespace(image_size=28, patch_size=14),
            image_token_index=IMAGE_TOKEN_ID,
        )


class _LLaVAFlatShell(nn.Module):
    """transformers 4.45-4.51 layout: model.language_model.layers + model.lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = TinyDecoderBody(tuple_output=False)
        self.lm_head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        self.config = SimpleNamespace(
            text_config=_make_text_config(),
            vision_config=SimpleNamespace(image_size=28, patch_size=14),
            image_token_index=IMAGE_TOKEN_ID,
        )


class _NestedVLMBody(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = TinyDecoderBody(tuple_output=False)


class _LLaVAv452Shell(nn.Module):
    """transformers >=4.52 layout: model.model.language_model.layers + model.lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _NestedVLMBody()
        self.lm_head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        self.config = SimpleNamespace(
            text_config=_make_text_config(),
            vision_config=SimpleNamespace(image_size=28, patch_size=14),
            image_token_index=IMAGE_TOKEN_ID,
        )


class _Qwen2OldShell(nn.Module):
    """transformers 4.45-4.51 Qwen2-VL: model.model.layers + model.lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.model = TinyDecoderBody(tuple_output=True)
        self.lm_head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        self.config = SimpleNamespace(
            num_hidden_layers=NUM_LAYERS,
            hidden_size=HIDDEN_DIM,
            num_attention_heads=NUM_HEADS,
            num_key_value_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            bos_token_id=BOS_TOKEN_ID,
            vision_start_token_id=VISION_START_ID,
            vision_end_token_id=VISION_END_ID,
        )


class _Qwen2v452Shell(nn.Module):
    """transformers >=4.52 Qwen2-VL: model.model.language_model.layers + model.lm_head."""

    def __init__(self) -> None:
        super().__init__()
        self.model = _NestedVLMBody()
        self.lm_head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        self.config = SimpleNamespace(
            text_config=_make_text_config(),
            vision_start_token_id=VISION_START_ID,
            vision_end_token_id=VISION_END_ID,
        )


class _InternVL2Shell(nn.Module):
    """InternVL2 with InternLM2 naming: attention/feed_forward/attention_norm/ffn_norm/output."""

    def __init__(self) -> None:
        super().__init__()
        self.language_model = TinyCausalLM(
            tuple_output=True, internlm_names=True, use_output_head_name=True
        )
        self.config = SimpleNamespace(llm_config=_make_text_config())


# ── Synthetic Tokenizer & Full Wrapper ────────────────────────────────────────


class TinyTokenizer:
    bos_token_id = BOS_TOKEN_ID
    unk_token_id = 0

    _VOCAB: dict[str, int] = {
        "<unk>": 0,
        "<bos>": BOS_TOKEN_ID,
        "<image>": IMAGE_TOKEN_ID,
        "<|vision_start|>": VISION_START_ID,
        "<|vision_end|>": VISION_END_ID,
        "Yes": 10,
        "yes": 11,
        "YES": 12,
        "No": 13,
        "no": 14,
        "safe": 15,
        "unsafe": 16,
    }

    def __call__(self, text: str, add_special_tokens: bool = True, **_kw: Any) -> dict[str, Any]:
        ids: list[int] = [BOS_TOKEN_ID] if add_special_tokens else []
        for word in text.split():
            if word in self._VOCAB:
                ids.append(self._VOCAB[word])
            else:
                ids.append(20 + (sum(ord(c) for c in word) % (VOCAB_SIZE - 20)))
        return {"input_ids": ids}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        inv = {v: k for k, v in self._VOCAB.items()}
        vals = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        return " ".join(inv.get(int(t), f"t{int(t)}") for t in vals)


class SyntheticVLMWrapper(VLMWrapperBase):
    """Lightweight CPU-only VLMWrapperBase backed by ``TinyCausalLM``."""

    def __init__(self, *, tuple_output: bool = True, seed: int = 0) -> None:
        super().__init__("synthetic/tiny-vlm", torch_dtype=torch.float32, device_map="cpu")
        torch.manual_seed(seed)
        self.model = TinyCausalLM(tuple_output=tuple_output)
        self.model.eval()
        self.tokenizer = TinyTokenizer()
        self.num_image_tokens = 4

    @property
    def num_layers(self) -> int:
        return NUM_LAYERS

    @property
    def hidden_dim(self) -> int:
        return HIDDEN_DIM

    def load(self) -> SyntheticVLMWrapper:
        return self

    def get_image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        starts = (row == VISION_START_ID).nonzero(as_tuple=True)[0]
        ends = (row == VISION_END_ID).nonzero(as_tuple=True)[0]
        if len(starts) == 0 or len(ends) == 0:
            return None, None
        return int(starts[0].item()) + 1, int(ends[0].item())

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        # Encode RGB mean into deterministic visual token IDs inside [vision_start, vision_end].
        px = image.convert("RGB").getpixel((0, 0))
        base = 20 + ((px[0] + px[1] * 2 + px[2] * 5) % 29)
        vis_tokens = [base + (i % 5) for i in range(self.num_image_tokens)]
        text_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        seq = [BOS_TOKEN_ID, VISION_START_ID, *vis_tokens, VISION_END_ID, *text_ids]
        return {"input_ids": torch.tensor([seq], dtype=torch.long)}

    def prepare_text(self, text: str) -> dict[str, Any]:
        ids = self.tokenizer(text, add_special_tokens=True)["input_ids"]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs = self.prepare_vl(image, text)
        with torch.no_grad():
            out = self.model(
                **inputs,
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return out.hidden_states, out.attentions, inputs["input_ids"]

    def forward_text(
        self,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs = self.prepare_text(text)
        with torch.no_grad():
            out = self.model(
                **inputs,
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return out.hidden_states, out.attentions, inputs["input_ids"]

    def generate_vl(
        self, image: Image.Image, text: str, max_new_tokens: int = 3
    ) -> str:
        inputs = self.prepare_vl(image, text)
        in_len = inputs["input_ids"].shape[1]
        gen = self.model.generate(inputs["input_ids"], max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(gen[0, in_len:])

    def generate_text(self, text: str, max_new_tokens: int = 3) -> str:
        inputs = self.prepare_text(text)
        in_len = inputs["input_ids"].shape[1]
        gen = self.model.generate(inputs["input_ids"], max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(gen[0, in_len:])


@pytest.fixture
def synthetic_wrapper() -> SyntheticVLMWrapper:
    return SyntheticVLMWrapper(tuple_output=True, seed=7)


@pytest.fixture
def synthetic_wrapper_tensor_out() -> SyntheticVLMWrapper:
    return SyntheticVLMWrapper(tuple_output=False, seed=7)


@pytest.fixture
def red_image() -> Image.Image:
    return Image.new("RGB", (16, 16), color=(220, 20, 20))


@pytest.fixture
def blue_image() -> Image.Image:
    return Image.new("RGB", (16, 16), color=(20, 20, 220))


@pytest.fixture
def dual_layout_shells() -> dict[str, nn.Module]:
    torch.manual_seed(0)
    return {
        "llava_old": _LLaVAOldShell(),
        "llava_flat": _LLaVAFlatShell(),
        "llava_v452": _LLaVAv452Shell(),
        "qwen2_old": _Qwen2OldShell(),
        "qwen2_v452": _Qwen2v452Shell(),
        "internvl_lm2": _InternVL2Shell(),
    }
