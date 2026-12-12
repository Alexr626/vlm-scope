"""LLaVA-1.5 / LLaVA-1.6 (NeXT) HuggingFace-native wrapper."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from .base import VLMWrapperBase

_DEFAULT_LLAVA_MODEL = "llava-hf/llava-1.5-7b-hf"
# CLIP ViT-L/14 mean pixel values in [0, 255] used by LLaVA-1.5 square padding.
_CLIP_MEAN_RGB = (123, 117, 104)

_LLAVA_CONFIGS: dict[str, dict[str, Any]] = {
    "llava-hf/llava-1.5-7b-hf": {
        "model_class": "LlavaForConditionalGeneration",
        "num_image_tokens": 576,
        "prompt_template": "USER: <image>\n{text}\nASSISTANT:",
        "text_only_template": "USER: {text}\nASSISTANT:",
        "caption_prompt": "Describe this image in detail.",
    },
    "llava-hf/llava-1.5-13b-hf": {
        "model_class": "LlavaForConditionalGeneration",
        "num_image_tokens": 576,
        "prompt_template": "USER: <image>\n{text}\nASSISTANT:",
        "text_only_template": "USER: {text}\nASSISTANT:",
        "caption_prompt": "Describe this image in detail.",
    },
    "llava-hf/llava-v1.6-vicuna-7b-hf": {
        "model_class": "LlavaNextForConditionalGeneration",
        "num_image_tokens": None,
        "prompt_template": "USER: <image>\n{text}\nASSISTANT:",
        "text_only_template": "USER: {text}\nASSISTANT:",
        "caption_prompt": "Describe this image in detail.",
    },
    "llava-hf/llava-v1.6-mistral-7b-hf": {
        "model_class": "LlavaNextForConditionalGeneration",
        "num_image_tokens": None,
        "prompt_template": "[INST] <image>\n{text} [/INST]",
        "text_only_template": "[INST] {text} [/INST]",
        "caption_prompt": "Describe this image in detail.",
    },
}


def pad_image_to_square(
    image: Image.Image,
    fill_color: tuple[int, int, int] = _CLIP_MEAN_RGB,
) -> Image.Image:
    """Pad a non-square PIL image to a centered square canvas."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w == h:
        return rgb
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_color)
    canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
    return canvas


class LLaVAWrapper(VLMWrapperBase):
    """Wrapper for HuggingFace-native LLaVA-1.5 and LLaVA-1.6 (NeXT) models."""

    def __init__(
        self,
        model_id: str = _DEFAULT_LLAVA_MODEL,
        *,
        pad_to_square: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, **kwargs)
        default_cfg = _LLAVA_CONFIGS[_DEFAULT_LLAVA_MODEL]
        cfg = _LLAVA_CONFIGS.get(model_id, default_cfg)
        self._model_class_name: str = cfg["model_class"]
        if model_id not in _LLAVA_CONFIGS and ("1.6" in model_id or "next" in model_id.lower()):
            self._model_class_name = "LlavaNextForConditionalGeneration"
        self._num_image_tokens_cfg: int | None = cfg["num_image_tokens"]
        self._prompt_template: str = cfg["prompt_template"]
        self._text_only_template: str = cfg["text_only_template"]
        self._caption_prompt: str = cfg["caption_prompt"]
        self.pad_to_square = pad_to_square

    def load(self) -> LLaVAWrapper:
        from transformers import AutoProcessor

        print(f"Loading processor from '{self.model_id}'...")
        self.processor = AutoProcessor.from_pretrained(self.model_id)

        print(f"Loading model ({self._model_class_name}) from '{self.model_id}'...")
        model_cls = self._get_model_class()
        self.model = model_cls.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
        )
        self.model.eval()
        self._print_diagnostics()
        print(f"  num_image_tokens  : {self.num_image_tokens}")
        print(f"  image_token_id    : {self.image_token_id}")
        return self

    def _get_model_class(self) -> Any:
        from transformers import (
            LlavaForConditionalGeneration,
            LlavaNextForConditionalGeneration,
        )

        mapping = {
            "LlavaForConditionalGeneration": LlavaForConditionalGeneration,
            "LlavaNextForConditionalGeneration": LlavaNextForConditionalGeneration,
        }
        return mapping[self._model_class_name]

    # ── Properties ─────────────────────────────────────────────────────────

    @property
    def num_layers(self) -> int:
        return int(self.model.config.text_config.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @property
    def num_attention_heads(self) -> int:
        return int(self.model.config.text_config.num_attention_heads)

    @property
    def image_token_id(self) -> int:
        return int(self.model.config.image_token_index)

    @property
    def num_image_tokens(self) -> int:
        if self._num_image_tokens_cfg is not None:
            return self._num_image_tokens_cfg
        vision_cfg = self.model.config.vision_config
        img_size = getattr(vision_cfg, "image_size", 336)
        patch_size = getattr(vision_cfg, "patch_size", 14)
        return int((img_size // patch_size) ** 2)

    # ── Token position helpers ─────────────────────────────────────────────

    def get_image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        """Return ``(start, end)`` visual-token span.

        Handles both pre-expanded ``input_ids`` (``transformers>=4.45``, where
        ``image_token_id`` is repeated ``num_image_tokens`` times) and legacy
        single-placeholder ``input_ids``.
        """
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        matches = (row == self.image_token_id).nonzero(as_tuple=True)[0]
        if len(matches) == 0:
            return None, None
        if len(matches) > 1:
            return int(matches[0].item()), int(matches[-1].item()) + 1
        img_pos = int(matches[0].item())
        return img_pos, img_pos + self.num_image_tokens

    def get_text_token_positions(self, input_ids: torch.Tensor) -> list[int]:
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        matches = (row == self.image_token_id).nonzero(as_tuple=True)[0]
        orig_len = int(row.shape[0])
        if len(matches) == 0:
            return list(range(orig_len))
        if len(matches) > 1:
            img_id = self.image_token_id
            return [i for i, tok in enumerate(row.tolist()) if tok != img_id]
        img_start = int(matches[0].item())
        img_end = img_start + self.num_image_tokens
        expanded_len = orig_len - 1 + self.num_image_tokens
        return list(range(img_start)) + list(range(img_end, expanded_len))

    # ── Input preparation ──────────────────────────────────────────────────

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        proc_image = pad_image_to_square(image) if self.pad_to_square else image
        prompt = self._prompt_template.format(text=text)
        inputs = self.processor(text=prompt, images=proc_image, return_tensors="pt")
        return {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    def prepare_text(self, text: str) -> dict[str, Any]:
        prompt = self._text_only_template.format(text=text)
        inputs = self.processor(text=prompt, return_tensors="pt")
        return {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    # ── Forward passes ─────────────────────────────────────────────────────

    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs = self.prepare_vl(image, text)
        with torch.no_grad():
            outputs = self.run_forward(
                inputs,
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return (
            outputs.hidden_states,
            outputs.attentions if output_attentions else None,
            inputs.get("input_ids"),
        )

    def forward_text(
        self,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs = self.prepare_text(text)
        with torch.no_grad():
            outputs = self.run_forward(
                inputs,
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return (
            outputs.hidden_states,
            outputs.attentions if output_attentions else None,
            inputs.get("input_ids"),
        )

    # ── Generation ─────────────────────────────────────────────────────────

    def generate_vl(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        inputs = self.prepare_vl(image, text)
        input_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.processor.decode(generated[0][input_len:], skip_special_tokens=True).strip()

    def generate_text(self, text: str, max_new_tokens: int = 256) -> str:
        inputs = self.prepare_text(text)
        input_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.processor.decode(generated[0][input_len:], skip_special_tokens=True).strip()

    def generate_caption(
        self,
        image: Image.Image,
        prompt: str | None = None,
        max_new_tokens: int = 200,
    ) -> str:
        return self.generate_vl(
            image, prompt or self._caption_prompt, max_new_tokens=max_new_tokens
        )

    def generate_captions_batch(
        self,
        images: list[Image.Image],
        prompt: str | None = None,
        max_new_tokens: int = 200,
    ) -> list[str]:
        cap_prompt = prompt or self._caption_prompt
        proc_images = [pad_image_to_square(img) if self.pad_to_square else img for img in images]
        prompts = [self._prompt_template.format(text=cap_prompt)] * len(proc_images)
        inputs = self.processor(
            text=prompts, images=proc_images, return_tensors="pt", padding=True
        )
        inputs = {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }
        input_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return [
            self.processor.decode(gen[input_len:], skip_special_tokens=True).strip()
            for gen in generated
        ]
