"""InternVL2 / InternVL2.5 wrapper."""

from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from .base import VLMWrapperBase

_INTERNVL_IMG_SIZE = 448
_INTERNVL_MEAN = (0.485, 0.456, 0.406)
_INTERNVL_STD = (0.229, 0.224, 0.225)


def _build_internvl_transform(input_size: int = _INTERNVL_IMG_SIZE) -> Any:
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    from torchvision.transforms.functional import InterpolationMode

    return Compose(
        [
            lambda img: img.convert("RGB") if img.mode != "RGB" else img,
            Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            ToTensor(),
            Normalize(mean=_INTERNVL_MEAN, std=_INTERNVL_STD),
        ]
    )


class InternVL2Wrapper(VLMWrapperBase):
    """Wrapper for OpenGVLab InternVL2 and InternVL2.5 checkpoints.

    Uses a deterministic single 448x448 tile (256 visual tokens) so visual token
    spans remain fixed across samples. Requires ``trust_remote_code=True`` and
    optional extras ``pip install 'vlm-scope[internvl]'``.
    """

    _IMG_START = "<img>"
    _IMG_END = "</img>"
    _IMG_CONTEXT = "<IMG_CONTEXT>"

    def __init__(
        self,
        model_id: str = "OpenGVLab/InternVL2-8B",
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("torch_dtype", torch.bfloat16)
        super().__init__(model_id, **kwargs)
        self._transform: Any = None
        self._img_context_token_id: int | None = None
        self._num_image_token: int = 256

    def load(self) -> InternVL2Wrapper:
        from transformers import AutoModel, AutoTokenizer

        print(f"Loading tokenizer from '{self.model_id}'...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True, use_fast=False
        )

        print(f"Loading model (AutoModel) from '{self.model_id}'...")
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.torch_dtype,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        try:
            self.model = AutoModel.from_pretrained(
                self.model_id, device_map=self.device_map, **load_kwargs
            )
        except (RuntimeError, AttributeError):
            # Workaround for InternVL2 remote code under transformers 5.x meta-device init.
            from transformers import PreTrainedModel

            orig_ctx = PreTrainedModel.get_init_context
            orig_mark = PreTrainedModel.mark_tied_weights_as_initialized

            @classmethod  # type: ignore[misc]
            def _no_meta_ctx(cls: Any, *args: Any, **kw: Any) -> list[Any]:
                ctxs = orig_ctx.__func__(cls, *args, **kw)
                return [c for c in ctxs if c != torch.device("meta")]

            def _safe_mark(self_inner: Any, loading_info: Any) -> Any:
                if not hasattr(self_inner, "all_tied_weights_keys"):
                    self_inner.all_tied_weights_keys = {}
                return orig_mark(self_inner, loading_info)

            PreTrainedModel.get_init_context = _no_meta_ctx  # type: ignore[assignment]
            PreTrainedModel.mark_tied_weights_as_initialized = _safe_mark  # type: ignore[assignment]
            try:
                self.model = AutoModel.from_pretrained(self.model_id, **load_kwargs)
            finally:
                PreTrainedModel.get_init_context = orig_ctx  # type: ignore[assignment]
                PreTrainedModel.mark_tied_weights_as_initialized = orig_mark  # type: ignore[assignment]
            if torch.cuda.is_available():
                self.model = self.model.cuda()

        self.model.eval()
        self._img_context_token_id = int(
            self.tokenizer.convert_tokens_to_ids(self._IMG_CONTEXT)
        )
        if hasattr(self.model, "img_context_token_id"):
            self.model.img_context_token_id = self._img_context_token_id

        self._num_image_token = int(getattr(self.model, "num_image_token", 256))
        self._transform = _build_internvl_transform()
        self._print_diagnostics()
        print(f"  num_image_tokens  : {self._num_image_token}")
        print(f"  img_context_token : {self._IMG_CONTEXT} (id={self._img_context_token_id})")
        return self

    # ── Properties ─────────────────────────────────────────────────────────

    @property
    def num_layers(self) -> int:
        return int(self.model.language_model.config.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.language_model.config.hidden_size)

    @property
    def num_image_tokens(self) -> int:
        return self._num_image_token

    # ── Token span helpers ─────────────────────────────────────────────────

    def get_image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        if self._img_context_token_id is None:
            return None, None
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        matches = (row == self._img_context_token_id).nonzero(as_tuple=True)[0]
        if len(matches) == 0:
            return None, None
        return int(matches[0].item()), int(matches[-1].item()) + 1

    # ── Input preparation ──────────────────────────────────────────────────

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        pixel_values = self._transform(image).unsqueeze(0)
        return pixel_values.to(device=self.device, dtype=self.torch_dtype)

    def _build_vl_prompt(self, text: str) -> str:
        img_block = self._IMG_START + self._IMG_CONTEXT * self._num_image_token + self._IMG_END
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{img_block}\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def _build_text_prompt(self, text: str) -> str:
        return (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def _splice_embeds(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None,
    ) -> torch.Tensor:
        input_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            vit_embeds = self.model.extract_feature(pixel_values)
            vit_embeds = vit_embeds.reshape(-1, vit_embeds.shape[-1])
            mask = input_ids == self._img_context_token_id
            flat = input_embeds.reshape(-1, input_embeds.shape[-1])
            flat_mask = mask.reshape(-1)
            if int(flat_mask.sum()) != vit_embeds.shape[0]:
                raise RuntimeError(
                    f"IMG_CONTEXT token count ({int(flat_mask.sum())}) does not "
                    f"match visual tokens produced ({vit_embeds.shape[0]})."
                )
            flat[flat_mask] = vit_embeds.to(flat.dtype)
            input_embeds = flat.reshape(input_embeds.shape)
        return input_embeds

    def _prepare_vl_with_ids(
        self, image: Image.Image, text: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt = self._build_vl_prompt(text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        pixel_values = self._preprocess_image(image)
        inputs_embeds = self._splice_embeds(input_ids, pixel_values)
        return inputs_embeds, input_ids

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        inputs_embeds, _ = self._prepare_vl_with_ids(image, text)
        return {"inputs_embeds": inputs_embeds}

    def prepare_text(self, text: str) -> dict[str, Any]:
        prompt = self._build_text_prompt(text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        return {"input_ids": input_ids}

    # ── Forward passes ─────────────────────────────────────────────────────

    def run_forward(
        self,
        inputs: dict[str, Any],
        *,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Any:
        return self.model.language_model(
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
        inputs_embeds, input_ids = self._prepare_vl_with_ids(image, text)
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
            inputs.get("input_ids"),
        )

    # ── Generation ─────────────────────────────────────────────────────────

    def _generate_embeds(
        self, input_ids: torch.Tensor, pixel_values: torch.Tensor | None, max_new_tokens: int
    ) -> str:
        inputs_embeds = self._splice_embeds(input_ids, pixel_values)
        with torch.no_grad():
            generated = self.model.language_model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                use_cache=True,
            )
        return self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()

    def generate_vl(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        prompt = self._build_vl_prompt(text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        pixel_values = self._preprocess_image(image)
        return self._generate_embeds(input_ids, pixel_values, max_new_tokens)

    def generate_text(self, text: str, max_new_tokens: int = 256) -> str:
        prompt = self._build_text_prompt(text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        return self._generate_embeds(input_ids, None, max_new_tokens)
