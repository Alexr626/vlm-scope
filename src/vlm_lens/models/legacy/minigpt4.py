"""Legacy Tier 2 wrapper for Vision-CAIR/MiniGPT-4 (requires external repo)."""

from __future__ import annotations

import os
from typing import Any

import torch
from PIL import Image

from ..base import VLMWrapperBase


class MiniGPT4Wrapper(VLMWrapperBase):
    """Wrapper for MiniGPT-4 (BLIP-2 ViT-G/14 + Q-Former + Vicuna-7B).

    Requires cloning ``Vision-CAIR/MiniGPT-4`` onto ``PYTHONPATH`` and setting
    ``MINIGPT4_CKPT`` (or passing ``ckpt_path=...``).
    """

    _PROMPT_TEMPLATE = "###Human: {} ###Assistant: "
    _TEXT_ONLY_TEMPLATE = "###Human: {} ###Assistant: "
    _END_SYM = "###"

    def __init__(
        self,
        model_id: str = "Vision-CAIR/MiniGPT-4",
        *,
        ckpt_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("torch_dtype", torch.float16)
        super().__init__(model_id, **kwargs)
        self._ckpt_path = ckpt_path
        self._vis_processor: Any = None

    def load(self) -> MiniGPT4Wrapper:
        try:
            import minigpt4.models.minigpt4  # noqa: F401
            from minigpt4.common.registry import registry
        except ImportError as e:
            raise ImportError(
                "MiniGPT-4 requires the Vision-CAIR/MiniGPT-4 repository on PYTHONPATH "
                "and MINIGPT4_CKPT set to a downloaded checkpoint."
            ) from e

        from omegaconf import OmegaConf
        from torchvision import transforms

        ckpt_path = self._ckpt_path or os.environ.get("MINIGPT4_CKPT", "")
        if not ckpt_path:
            raise ValueError(
                "MiniGPT-4 checkpoint not specified; pass ckpt_path= or set MINIGPT4_CKPT."
            )

        model_cfg = OmegaConf.create(
            {
                "arch": "minigpt4",
                "model_type": "pretrain_vicuna0",
                "max_txt_len": 160,
                "end_sym": self._END_SYM,
                "low_resource": True,
                "prompt_template": self._PROMPT_TEMPLATE,
                "ckpt": ckpt_path,
            }
        )
        model_cls = registry.get_model_class("minigpt4")
        self.model = model_cls.from_config(model_cfg)
        self.model.eval()
        self.tokenizer = self.model.llama_tokenizer

        self._vis_processor = transforms.Compose(
            [
                transforms.Resize(
                    (224, 224), interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )
        self._print_diagnostics()
        return self

    @property
    def device(self) -> torch.device:
        return next(self.model.llama_model.parameters()).device

    @property
    def num_layers(self) -> int:
        return int(self.model.llama_model.config.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.llama_model.config.hidden_size)

    def _prepare_vl_embeds(
        self, image: Image.Image, text: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pixel_values = self._vis_processor(image.convert("RGB")).unsqueeze(0).to(
            device=self.device, dtype=self.torch_dtype
        )
        with torch.no_grad():
            image_embeds, _ = self.model.encode_img(pixel_values)

        prompt = self._PROMPT_TEMPLATE.format("<Img><ImageHere></Img> " + text)
        before_text, after_text = prompt.split("<ImageHere>", 1)
        before_ids = self.tokenizer(
            before_text, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(self.device)
        after_ids = self.tokenizer(
            after_text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)

        embed_fn = self.model.llama_model.get_input_embeddings()
        inputs_embeds = torch.cat(
            [embed_fn(before_ids), image_embeds, embed_fn(after_ids)], dim=1
        )
        input_ids = torch.zeros(
            1, inputs_embeds.shape[1], dtype=torch.long, device=self.device
        )
        return inputs_embeds, input_ids

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        inputs_embeds, _ = self._prepare_vl_embeds(image, text)
        return {"inputs_embeds": inputs_embeds}

    def prepare_text(self, text: str) -> dict[str, Any]:
        prompt = self._TEXT_ONLY_TEMPLATE.format(text)
        input_ids = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(self.device)
        return {"input_ids": input_ids}

    def run_forward(
        self,
        inputs: dict[str, Any],
        *,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Any:
        return self.model.llama_model(
            **inputs,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs_embeds, input_ids = self._prepare_vl_embeds(image, text)
        with torch.no_grad():
            outputs = self.run_forward(
                {"inputs_embeds": inputs_embeds},
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return (
            outputs.hidden_states,
            outputs.attentions if output_attentions else None,
            input_ids,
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
            inputs["input_ids"],
        )

    def generate_vl(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        inputs_embeds, _ = self._prepare_vl_embeds(image, text)
        with torch.no_grad():
            generated = self.model.llama_model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        output = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        if self._END_SYM in output:
            output = output[: output.index(self._END_SYM)]
        return output.strip()

    def generate_text(self, text: str, max_new_tokens: int = 256) -> str:
        inputs = self.prepare_text(text)
        input_ids = inputs["input_ids"]
        input_len = int(input_ids.shape[1])
        with torch.no_grad():
            generated = self.model.llama_model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        output = self.tokenizer.decode(generated[0][input_len:], skip_special_tokens=True)
        if self._END_SYM in output:
            output = output[: output.index(self._END_SYM)]
        return output.strip()
