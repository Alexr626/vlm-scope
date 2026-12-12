"""Legacy Tier 2 wrapper for ShareGPT4V-7B (Lin-Chen/ShareGPT4V-7B)."""

from __future__ import annotations

import json
from typing import Any

import torch
from PIL import Image

from ..base import VLMWrapperBase


def _build_mm_projector(mm_hidden_size: int, hidden_size: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(mm_hidden_size, hidden_size),
        torch.nn.GELU(),
        torch.nn.Linear(hidden_size, hidden_size),
    )


class ShareGPT4VWrapper(VLMWrapperBase):
    """Wrapper for ShareGPT4V-7B (CLIP ViT-L/14@336 + 2-layer MLP + Vicuna-7B)."""

    _PROMPT_TEMPLATE = "USER: <image>\n{text}\nASSISTANT:"
    _TEXT_ONLY_TEMPLATE = "USER: {text}\nASSISTANT:"
    _CAPTION_PROMPT = "Describe this image in detail."

    def __init__(
        self,
        model_id: str = "Lin-Chen/ShareGPT4V-7B",
        **kwargs: Any,
    ) -> None:
        super().__init__(model_id, **kwargs)
        self._image_processor: Any = None
        self._vision_tower: Any = None
        self._mm_projector: Any = None
        self._mm_vision_select_layer: int = -2

    def load(self) -> ShareGPT4VWrapper:
        from huggingface_hub import hf_hub_download
        from transformers import (
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPVisionModel,
            LlamaConfig,
            LlamaForCausalLM,
        )

        print(f"Loading tokenizer from '{self.model_id}'...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=False)

        cfg_path = hf_hub_download(self.model_id, "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            raw_cfg = json.load(f)
        vision_tower_id = raw_cfg.get("mm_vision_tower", "openai/clip-vit-large-patch14-336")
        mm_hidden_size = int(raw_cfg.get("mm_hidden_size", 1024))
        self._mm_vision_select_layer = int(raw_cfg.get("mm_vision_select_layer", -2))

        print(f"Loading LLM backbone (LlamaForCausalLM) from '{self.model_id}'...")
        llama_config = LlamaConfig.from_pretrained(self.model_id)
        self.model = LlamaForCausalLM.from_pretrained(
            self.model_id,
            config=llama_config,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            ignore_mismatched_sizes=True,
        )
        self.model.eval()

        print(f"Loading vision tower from '{vision_tower_id}'...")
        self._vision_tower = CLIPVisionModel.from_pretrained(
            vision_tower_id, torch_dtype=self.torch_dtype
        )
        self._vision_tower.eval()
        self._vision_tower.to(self.device)
        self._image_processor = CLIPImageProcessor.from_pretrained(vision_tower_id)

        print("Loading multimodal projector weights...")
        self._mm_projector = _build_mm_projector(mm_hidden_size, self.hidden_dim)
        idx_path = hf_hub_download(self.model_id, "pytorch_model.bin.index.json")
        with open(idx_path, encoding="utf-8") as f:
            index = json.load(f)

        proj_files: set[str] = set()
        proj_key_map: dict[str, str] = {}
        for key, shard in index["weight_map"].items():
            if "mm_projector" in key:
                proj_files.add(shard)
                proj_key_map[key] = key.replace("model.mm_projector.", "")

        proj_state: dict[str, torch.Tensor] = {}
        for shard_name in proj_files:
            shard_path = hf_hub_download(self.model_id, shard_name)
            shard_weights = torch.load(shard_path, map_location="cpu", weights_only=True)
            for full_key, local_key in proj_key_map.items():
                if full_key in shard_weights:
                    proj_state[local_key] = shard_weights[full_key]
        self._mm_projector.load_state_dict(proj_state)
        self._mm_projector.to(device=self.device, dtype=self.torch_dtype)
        self._mm_projector.eval()

        self._print_diagnostics()
        return self

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        pixel_values = self._image_processor(image, return_tensors="pt")["pixel_values"].to(
            device=self.device, dtype=self.torch_dtype
        )
        vit_out = self._vision_tower(pixel_values, output_hidden_states=True)
        image_features = vit_out.hidden_states[self._mm_vision_select_layer][:, 1:, :]
        return self._mm_projector(image_features)

    def _prepare_vl_embeds(
        self, image: Image.Image, text: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = self._PROMPT_TEMPLATE.format(text=text)
        image_features = self._encode_image(image)
        embed_fn = self.model.get_input_embeddings()

        if "<image>" not in prompt:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
            return embed_fn(input_ids), input_ids

        before_text, after_text = prompt.split("<image>", 1)
        before_ids = self.tokenizer(
            before_text, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(self.device)
        after_ids = self.tokenizer(
            after_text, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)

        before_embeds = embed_fn(before_ids)
        after_embeds = embed_fn(after_ids)
        image_features = image_features.to(
            dtype=before_embeds.dtype, device=before_embeds.device
        )
        inputs_embeds = torch.cat([before_embeds, image_features, after_embeds], dim=1)
        input_ids = torch.zeros(
            1, inputs_embeds.shape[1], dtype=torch.long, device=self.device
        )
        return inputs_embeds, input_ids

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        inputs_embeds, _ = self._prepare_vl_embeds(image, text)
        return {"inputs_embeds": inputs_embeds}

    def prepare_text(self, text: str) -> dict[str, Any]:
        prompt = self._TEXT_ONLY_TEMPLATE.format(text=text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        return {"input_ids": input_ids}

    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        inputs_embeds, input_ids = self._prepare_vl_embeds(image, text)
        with torch.no_grad():
            outputs = self.model.model(
                inputs_embeds=inputs_embeds,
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
            outputs = self.model.model(
                input_ids=inputs["input_ids"],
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
            generated = self.model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()

    def generate_text(self, text: str, max_new_tokens: int = 256) -> str:
        inputs = self.prepare_text(text)
        input_ids = inputs["input_ids"]
        input_len = int(input_ids.shape[1])
        with torch.no_grad():
            generated = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        return self.tokenizer.decode(generated[0][input_len:], skip_special_tokens=True).strip()
