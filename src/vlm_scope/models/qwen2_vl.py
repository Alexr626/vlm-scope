"""Qwen2-VL / Qwen2.5-VL HuggingFace-native wrapper."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from .base import VLMWrapperBase

_QWEN_VISION_START = "<|vision_start|>"
_QWEN_VISION_END = "<|vision_end|>"
_QWEN_IMAGE_PAD = "<|image_pad|>"

_QWEN_FALLBACK_VL_TEMPLATE = (
    f"USER: {_QWEN_VISION_START}{_QWEN_IMAGE_PAD}{_QWEN_VISION_END}{{text}}\nASSISTANT:"
)
_QWEN_FALLBACK_TEXT_TEMPLATE = "USER: {text}\nASSISTANT:"

_QWEN_CONFIGS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen2-VL-7B": {
        "model_class": "Qwen2VLForConditionalGeneration",
        "use_chat_template": True,
        "caption_prompt": "Describe this image in detail.",
    },
    "Qwen/Qwen2-VL-7B-Instruct": {
        "model_class": "Qwen2VLForConditionalGeneration",
        "use_chat_template": True,
        "caption_prompt": "Describe this image in detail.",
    },
    "Qwen/Qwen2.5-VL-3B-Instruct": {
        "model_class": "Qwen2_5_VLForConditionalGeneration",
        "use_chat_template": True,
        "caption_prompt": "Describe this image in detail.",
    },
    "Qwen/Qwen2.5-VL-7B-Instruct": {
        "model_class": "Qwen2_5_VLForConditionalGeneration",
        "use_chat_template": True,
        "caption_prompt": "Describe this image in detail.",
    },
}


class Qwen2VLWrapper(VLMWrapperBase):
    """Wrapper for HuggingFace-native Qwen2-VL and Qwen2.5-VL checkpoints."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        *,
        max_pixels: int | None = 512 * 28 * 28,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("torch_dtype", torch.bfloat16)
        super().__init__(model_id, **kwargs)
        default_cls = (
            "Qwen2_5_VLForConditionalGeneration"
            if "2.5" in model_id
            else "Qwen2VLForConditionalGeneration"
        )
        cfg = _QWEN_CONFIGS.get(
            model_id,
            {
                "model_class": default_cls,
                "use_chat_template": True,
                "caption_prompt": "Describe this image in detail.",
            },
        )
        self._model_class_name: str = cfg["model_class"]
        self._use_chat_template: bool = cfg["use_chat_template"]
        self._caption_prompt: str = cfg["caption_prompt"]
        self._max_pixels = max_pixels
        self._chat_template_ok: bool | None = None

    def load(self) -> Qwen2VLWrapper:
        from transformers import AutoProcessor

        print(f"Loading processor from '{self.model_id}'...")
        proc_kwargs: dict[str, Any] = {}
        if self._max_pixels is not None:
            proc_kwargs["max_pixels"] = self._max_pixels
        self.processor = AutoProcessor.from_pretrained(self.model_id, **proc_kwargs)

        print(f"Loading model ({self._model_class_name}) from '{self.model_id}'...")
        model_cls = self._get_model_class()
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.torch_dtype,
            "device_map": self.device_map,
        }
        if self.device_map == "auto" and torch.cuda.is_available():
            total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_vram_gib < 20:
                gpu_budget = f"{max(int(total_vram_gib) - 5, 2)}GiB"
                load_kwargs["max_memory"] = {0: gpu_budget, "cpu": "24GiB"}
                print(
                    f"  GPU < 20 GiB detected ({total_vram_gib:.1f} GiB) — "
                    f"capping GPU budget to {gpu_budget}"
                )
        self.model = model_cls.from_pretrained(self.model_id, **load_kwargs)
        self.model.eval()
        self._print_diagnostics()
        effective_max = getattr(self.processor.image_processor, "max_pixels", "unknown")
        print(f"  max_pixels        : {effective_max}")
        return self

    def _get_model_class(self) -> Any:
        if self._model_class_name == "Qwen2_5_VLForConditionalGeneration":
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration

                return Qwen2_5_VLForConditionalGeneration
            except ImportError as e:
                raise ImportError(
                    f"Qwen2.5-VL requires transformers>=4.49. Original error: {e}"
                ) from e
        if self._model_class_name == "Qwen2VLForConditionalGeneration":
            try:
                from transformers import Qwen2VLForConditionalGeneration

                return Qwen2VLForConditionalGeneration
            except ImportError as e:
                raise ImportError(
                    f"Qwen2-VL requires transformers>=4.45. Original error: {e}"
                ) from e
        raise ValueError(f"Unknown Qwen model class: {self._model_class_name}")

    # ── Properties ─────────────────────────────────────────────────────────

    @property
    def num_layers(self) -> int:
        cfg = self.model.config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            return int(cfg.text_config.num_hidden_layers)
        return int(cfg.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        cfg = self.model.config
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            return int(cfg.text_config.hidden_size)
        return int(cfg.hidden_size)

    # ── Token span helpers ─────────────────────────────────────────────────

    def _token_id(self, token: str) -> int | None:
        tid = self.processor.tokenizer.convert_tokens_to_ids(token)
        if tid is None or tid == self.processor.tokenizer.unk_token_id:
            return None
        return int(tid)

    def get_image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        vs_id = self._token_id(_QWEN_VISION_START)
        ve_id = self._token_id(_QWEN_VISION_END)
        if vs_id is None or ve_id is None:
            return None, None
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        starts = (row == vs_id).nonzero(as_tuple=True)[0]
        ends = (row == ve_id).nonzero(as_tuple=True)[0]
        if len(starts) == 0 or len(ends) == 0:
            return None, None
        return int(starts[0].item()) + 1, int(ends[0].item())

    def get_text_token_positions(self, input_ids: torch.Tensor) -> list[int]:
        vs_id = self._token_id(_QWEN_VISION_START)
        ve_id = self._token_id(_QWEN_VISION_END)
        pad_id = self._token_id(_QWEN_IMAGE_PAD)
        vision_ids = {i for i in (vs_id, ve_id, pad_id) if i is not None}
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        return [i for i, tok in enumerate(row.tolist()) if tok not in vision_ids]

    # ── Input preparation ──────────────────────────────────────────────────

    def _build_prompt(
        self, kind: str, text: str, image: Image.Image | None = None
    ) -> str:
        if self._use_chat_template and self._chat_template_ok is not False:
            try:
                if kind == "vl":
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image},
                                {"type": "text", "text": text},
                            ],
                        }
                    ]
                else:
                    messages = [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": text}],
                        }
                    ]
                prompt = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                if prompt:
                    self._chat_template_ok = True
                    return prompt
                self._chat_template_ok = False
            except Exception as e:
                if self._chat_template_ok is None:
                    print(
                        f"[Qwen2VLWrapper] chat template unavailable for '{self.model_id}' "
                        f"({type(e).__name__}: {e}) — falling back to completion template."
                    )
                self._chat_template_ok = False

        if kind == "vl":
            return _QWEN_FALLBACK_VL_TEMPLATE.format(text=text)
        return _QWEN_FALLBACK_TEXT_TEMPLATE.format(text=text)

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        prompt = self._build_prompt("vl", text, image=image)
        inputs = self.processor(
            text=[prompt], images=[image], return_tensors="pt", padding=True
        )
        return {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    def prepare_text(self, text: str) -> dict[str, Any]:
        prompt = self._build_prompt("text", text)
        inputs = self.processor(text=[prompt], return_tensors="pt", padding=True)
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

    def _generate_from_inputs(self, inputs: dict[str, Any], max_new_tokens: int) -> str:
        input_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.processor.decode(generated[0][input_len:], skip_special_tokens=True).strip()

    def generate_vl(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        return self._generate_from_inputs(self.prepare_vl(image, text), max_new_tokens)

    def generate_text(self, text: str, max_new_tokens: int = 256) -> str:
        return self._generate_from_inputs(self.prepare_text(text), max_new_tokens)

    def generate_caption(
        self,
        image: Image.Image,
        prompt: str | None = None,
        max_new_tokens: int = 200,
    ) -> str:
        return self.generate_vl(
            image, prompt or self._caption_prompt, max_new_tokens=max_new_tokens
        )
