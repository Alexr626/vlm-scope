"""Unified structural inspection of VLM language-backbone internals.

Supports both legacy and modern ``transformers`` (4.45 through 5.x) module
layouts across LLaVA, Qwen2-VL / Qwen2.5-VL, InternVL2 / InternVL2.5,
ShareGPT4V, MiniGPT-4, Qwen-VL, and raw PyTorch decoder fixtures.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _resolve_decoder_and_layers(
    lm_root: nn.Module,
) -> tuple[nn.Module, nn.ModuleList]:
    """Locate ``(decoder_body, layers_modulelist)`` across HF layouts.

    Resolution priority handles:
      1. ``root.model.language_model.layers`` (HF >=4.52 LLaVA & Qwen2-VL)
      2. ``root.language_model.model.layers`` (HF <4.45 LLaVA & InternVL2)
      3. ``root.language_model.layers``       (HF 4.45-4.51 LLaVA)
      4. ``root.model.layers``                (HF 4.45-4.51 Qwen2-VL, LlamaForCausalLM)
      5. ``root.transformer.h``               (legacy Qwen-VL)
      6. ``root.layers`` / ``root.h``         (bare decoder body)
    """
    candidates: list[Any] = []

    inner_model = getattr(lm_root, "model", None)
    if isinstance(inner_model, nn.Module):
        nested_lm = getattr(inner_model, "language_model", None)
        if isinstance(nested_lm, nn.Module):
            candidates.append(nested_lm)

    top_lm = getattr(lm_root, "language_model", None)
    if isinstance(top_lm, nn.Module):
        top_lm_inner = getattr(top_lm, "model", None)
        if isinstance(top_lm_inner, nn.Module):
            candidates.append(top_lm_inner)
        candidates.append(top_lm)

    if isinstance(inner_model, nn.Module):
        candidates.append(inner_model)

    transformer = getattr(lm_root, "transformer", None)
    if isinstance(transformer, nn.Module):
        candidates.append(transformer)

    candidates.append(lm_root)

    for body in candidates:
        for attr in ("layers", "h"):
            layers = getattr(body, attr, None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return body, layers

    raise AttributeError(
        f"Could not locate transformer decoder layers on {type(lm_root).__name__}. "
        "Checked .model.language_model.layers, .language_model.model.layers, "
        ".language_model.layers, .model.layers, .transformer.h, and .layers."
    )


def _resolve_lm_head(lm_root: nn.Module) -> nn.Module:
    """Locate the vocabulary projection head across HF & InternLM2 layouts."""
    top_lm = getattr(lm_root, "language_model", None)
    candidates = [
        getattr(lm_root, "lm_head", None),
        getattr(top_lm, "lm_head", None) if top_lm is not None else None,
        getattr(top_lm, "output", None) if top_lm is not None else None,
        getattr(lm_root, "output", None),
    ]
    for cand in candidates:
        if isinstance(cand, nn.Module):
            return cand
    raise AttributeError(
        f"Could not locate lm_head/output projection on {type(lm_root).__name__}."
    )


def _resolve_text_config(lm_root: nn.Module, decoder_body: nn.Module) -> Any:
    """Return the config object carrying language-backbone hyperparameters."""
    root_cfg = getattr(lm_root, "config", None)
    if root_cfg is not None:
        text_cfg = getattr(root_cfg, "text_config", None)
        if text_cfg is not None:
            return text_cfg

    top_lm = getattr(lm_root, "language_model", None)
    if top_lm is not None and getattr(top_lm, "config", None) is not None:
        return top_lm.config

    if getattr(decoder_body, "config", None) is not None:
        return decoder_body.config

    if root_cfg is not None:
        return root_cfg

    return None


class ModelInternals:
    """Uniform structural accessor for VLM transformer decoder internals.

    All layer indices ``i`` are **0-based** transformer block indices
    (``0 <= i < num_layers``).
    """

    def __init__(self, target: Any) -> None:
        if isinstance(target, nn.Module):
            self._wrapper: Any = None
            self._root: nn.Module = target
        elif hasattr(target, "model") and isinstance(target.model, nn.Module):
            self._wrapper = target
            self._root = target.model
        else:
            raise TypeError(
                f"Expected a VLMWrapperBase or torch.nn.Module, got {type(target).__name__}."
            )

        # MiniGPT-4 wraps its LLaMA backbone under `.llama_model`.
        llama_model = getattr(self._root, "llama_model", None)
        self._lm_root: nn.Module = (
            llama_model if isinstance(llama_model, nn.Module) else self._root
        )

        self._decoder_body, self._layers = _resolve_decoder_and_layers(self._lm_root)
        self._text_config = _resolve_text_config(self._lm_root, self._decoder_body)

    # ── Core structural attributes ─────────────────────────────────────────

    @property
    def root(self) -> nn.Module:
        """Top-level ``nn.Module`` backing the wrapper or model."""
        return self._root

    @property
    def decoder_body(self) -> nn.Module:
        """Module directly owning ``layers`` / ``norm`` / ``rotary_emb``."""
        return self._decoder_body

    @property
    def layers(self) -> nn.ModuleList:
        """``nn.ModuleList`` of transformer decoder blocks (0-indexed)."""
        return self._layers

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def layer(self, i: int) -> nn.Module:
        """Return transformer block ``i`` (supports negative indexing)."""
        return self._layers[i]

    def attn(self, i: int) -> nn.Module:
        """Return the self-attention submodule of layer ``i``."""
        block = self.layer(i)
        for attr in ("self_attn", "attention", "attn"):
            mod = getattr(block, attr, None)
            if isinstance(mod, nn.Module):
                return mod
        raise AttributeError(
            f"Layer {i} ({type(block).__name__}) has no self_attn / attention / attn submodule."
        )

    def mlp(self, i: int) -> nn.Module:
        """Return the feed-forward / MLP submodule of layer ``i``."""
        block = self.layer(i)
        for attr in ("mlp", "feed_forward"):
            mod = getattr(block, attr, None)
            if isinstance(mod, nn.Module):
                return mod
        raise AttributeError(
            f"Layer {i} ({type(block).__name__}) has no mlp / feed_forward submodule."
        )

    def input_layernorm(self, i: int) -> nn.Module:
        """Return the pre-attention normalization module of layer ``i``."""
        block = self.layer(i)
        for attr in ("input_layernorm", "attention_norm", "ln_1"):
            mod = getattr(block, attr, None)
            if isinstance(mod, nn.Module):
                return mod
        raise AttributeError(
            f"Layer {i} ({type(block).__name__}) has no input_layernorm / attention_norm / ln_1."
        )

    def post_attention_layernorm(self, i: int) -> nn.Module:
        """Return the pre-MLP normalization module of layer ``i``."""
        block = self.layer(i)
        for attr in ("post_attention_layernorm", "ffn_norm", "ln_2"):
            mod = getattr(block, attr, None)
            if isinstance(mod, nn.Module):
                return mod
        raise AttributeError(
            f"Layer {i} ({type(block).__name__}) has no post_attention_layernorm / ffn_norm / ln_2."
        )

    @property
    def final_norm(self) -> nn.Module:
        """Return the final normalization module before ``lm_head``."""
        for container in (
            self._decoder_body,
            getattr(self._lm_root, "language_model", None),
            self._lm_root,
        ):
            if container is None:
                continue
            for attr in ("norm", "ln_f"):
                mod = getattr(container, attr, None)
                if isinstance(mod, nn.Module):
                    return mod
        raise AttributeError(
            f"Could not locate final_norm (.norm / .ln_f) on {type(self._lm_root).__name__}."
        )

    @property
    def lm_head(self) -> nn.Module:
        """Return the vocabulary unembedding projection."""
        return _resolve_lm_head(self._lm_root)

    @property
    def rotary_emb(self) -> nn.Module | None:
        """Return the RoPE module (decoder-level in HF >=4.46 or attention-level earlier)."""
        rope = getattr(self._decoder_body, "rotary_emb", None)
        if isinstance(rope, nn.Module):
            return rope
        try:
            attn0 = self.attn(0)
        except AttributeError:
            return None
        rope = getattr(attn0, "rotary_emb", None)
        return rope if isinstance(rope, nn.Module) else None

    # ── Parameter & projection helpers ─────────────────────────────────────

    def rmsnorm_params(
        self, i: int, site: str = "input"
    ) -> tuple[torch.Tensor, float]:
        """Return ``(weight, eps)`` for the RMSNorm/LayerNorm at layer ``i``.

        Args:
            i: 0-based layer index.
            site: ``"input"`` (pre-attention) or ``"post_attention"`` (pre-MLP).
        """
        if site == "input":
            norm = self.input_layernorm(i)
        elif site == "post_attention":
            norm = self.post_attention_layernorm(i)
        else:
            raise ValueError(f"site must be 'input' or 'post_attention', got {site!r}")
        weight = getattr(norm, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise AttributeError(f"Norm module {type(norm).__name__} has no Tensor .weight.")
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        return weight, eps

    def qk_proj(self, i: int) -> tuple[nn.Module, nn.Module]:
        """Return ``(q_proj, k_proj)`` projection modules for layer ``i``."""
        attn = self.attn(i)
        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        if isinstance(q_proj, nn.Module) and isinstance(k_proj, nn.Module):
            return q_proj, k_proj
        fused = [n for n in ("wqkv", "c_attn", "qkv_proj") if hasattr(attn, n)]
        hint = f" Found fused projection {fused}." if fused else ""
        raise AttributeError(
            f"Attention module {type(attn).__name__} at layer {i} does not expose "
            f"separate q_proj and k_proj modules.{hint}"
        )

    # ── Architectural geometry ─────────────────────────────────────────────

    @property
    def hidden_dim(self) -> int:
        if self._text_config is not None and hasattr(self._text_config, "hidden_size"):
            return int(self._text_config.hidden_size)
        if self._wrapper is not None:
            return int(self._wrapper.hidden_dim)
        weight, _ = self.rmsnorm_params(0)
        return int(weight.shape[0])

    @property
    def num_heads(self) -> int:
        if self._text_config is not None and hasattr(
            self._text_config, "num_attention_heads"
        ):
            return int(self._text_config.num_attention_heads)
        attn0 = self.attn(0)
        for attr in ("num_heads", "num_attention_heads"):
            val = getattr(attn0, attr, None)
            if val is not None:
                return int(val)
        raise AttributeError(
            f"Cannot determine num_heads for {type(self._lm_root).__name__}."
        )

    @property
    def num_kv_heads(self) -> int:
        if self._text_config is not None:
            kv = getattr(self._text_config, "num_key_value_heads", None)
            if kv is not None:
                return int(kv)
        attn0 = self.attn(0)
        kv = getattr(attn0, "num_key_value_heads", None)
        if kv is not None:
            return int(kv)
        return self.num_heads

    @property
    def head_dim(self) -> int:
        if self._text_config is not None:
            hd = getattr(self._text_config, "head_dim", None)
            if hd is not None:
                return int(hd)
        attn0 = self.attn(0)
        hd = getattr(attn0, "head_dim", None)
        if hd is not None:
            return int(hd)
        return self.hidden_dim // self.num_heads

    # ── Sequence position helpers ──────────────────────────────────────────

    def image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        """Return ``(start, end)`` half-open index span of visual tokens."""
        if self._wrapper is not None:
            return self._wrapper.get_image_token_span(input_ids)

        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        cfg = getattr(self._root, "config", None)
        if cfg is None:
            return None, None

        vs_id = getattr(cfg, "vision_start_token_id", None)
        ve_id = getattr(cfg, "vision_end_token_id", None)
        if vs_id is not None and ve_id is not None:
            starts = (row == vs_id).nonzero(as_tuple=True)[0]
            ends = (row == ve_id).nonzero(as_tuple=True)[0]
            if len(starts) > 0 and len(ends) > 0:
                return int(starts[0].item()) + 1, int(ends[0].item())

        img_id = getattr(cfg, "image_token_index", getattr(cfg, "image_token_id", None))
        if img_id is not None:
            matches = (row == img_id).nonzero(as_tuple=True)[0]
            if len(matches) == 0:
                return None, None
            if len(matches) > 1:
                return int(matches[0].item()), int(matches[-1].item()) + 1
            start = int(matches[0].item())
            vision_cfg = getattr(cfg, "vision_config", None)
            if vision_cfg is not None:
                img_size = getattr(vision_cfg, "image_size", 336)
                patch_size = getattr(vision_cfg, "patch_size", 14)
                n_vis = (img_size // patch_size) ** 2
                return start, start + n_vis
            return start, start + 1

        return None, None

    def bos_position(self, input_ids: torch.Tensor) -> int | None:
        """Return the position of the first BOS token in ``input_ids``, or ``None``."""
        bos_id: int | None = None
        if self._wrapper is not None and self._wrapper.tokenizer is not None:
            bos_id = getattr(self._wrapper.tokenizer, "bos_token_id", None)
        if bos_id is None and self._text_config is not None:
            bos_id = getattr(self._text_config, "bos_token_id", None)
        if bos_id is None:
            cfg = getattr(self._root, "config", None)
            bos_id = getattr(cfg, "bos_token_id", None) if cfg is not None else None
        if bos_id is None:
            return None

        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        matches = (row == bos_id).nonzero(as_tuple=True)[0]
        if len(matches) == 0:
            return None
        return int(matches[0].item())

    # ── Verification ───────────────────────────────────────────────────────

    def verify(self) -> None:
        """Touch every structural accessor at layer 0 to fail fast on mismatch."""
        _ = self.layers
        _ = self.layer(0)
        _ = self.attn(0)
        _ = self.mlp(0)
        _ = self.input_layernorm(0)
        _ = self.post_attention_layernorm(0)
        _ = self.final_norm
        _ = self.lm_head


def get_internals(model_or_wrapper: Any) -> ModelInternals:
    """Construct a :class:`ModelInternals` accessor for a wrapper or ``nn.Module``."""
    if isinstance(model_or_wrapper, ModelInternals):
        return model_or_wrapper
    return ModelInternals(model_or_wrapper)
