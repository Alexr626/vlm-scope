"""Abstract base class for Vision-Language Model wrappers."""

from __future__ import annotations

import gc
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from PIL import Image


def normalize_model_name(model_id: str) -> str:
    """Normalize a HuggingFace model_id to a lowercase directory-safe name.

    Examples:
        ``llava-hf/llava-1.5-7b-hf`` -> ``llava-1.5-7b-hf``
        ``OpenGVLab/InternVL2_5-8B-MPO`` -> ``internvl2.5-8b-mpo``
        ``Qwen/Qwen2.5-VL-7B-Instruct`` -> ``qwen2.5-vl-7b-instruct``
    """
    name = model_id.split("/")[-1].lower()
    # InternVL uses underscores for dotted versions (InternVL2_5 -> internvl2.5)
    return re.sub(r"(\d)_(\d)", r"\1.\2", name)


class VLMWrapperBase(ABC):
    """Common interface for multimodal model wrappers used by ``vlm_scope``."""

    def __init__(
        self,
        model_id: str,
        torch_dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
    ) -> None:
        self.model_id = model_id
        self.torch_dtype = torch_dtype
        self.device_map = device_map
        self.model: Any = None
        self.processor: Any = None
        self._tokenizer: Any = None

    # ── Common properties ──────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        return normalize_model_name(self.model_id)

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is not None:
            return self._tokenizer
        if self.processor is not None and hasattr(self.processor, "tokenizer"):
            return self.processor.tokenizer
        return None

    @tokenizer.setter
    def tokenizer(self, value: Any) -> None:
        self._tokenizer = value

    @property
    def device(self) -> torch.device:
        if self.model is None:
            raise RuntimeError("Model has not been loaded yet; call .load() first.")
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def internals(self):
        """Return a :class:`~vlm_scope.models.ModelInternals` view of this model."""
        from .internals import get_internals

        return get_internals(self)

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Number of transformer decoder layers in the language backbone."""

    @property
    @abstractmethod
    def hidden_dim(self) -> int:
        """Hidden size (residual stream width) of the language backbone."""

    # ── Required subclass interface ────────────────────────────────────────

    @abstractmethod
    def load(self) -> VLMWrapperBase:
        """Load weights and processor/tokenizer onto ``device_map``."""

    @abstractmethod
    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        """Prepare model forward kwargs for an image + text prompt."""

    @abstractmethod
    def prepare_text(self, text: str) -> dict[str, Any]:
        """Prepare model forward kwargs for a text-only prompt."""

    @contextmanager
    def prepared_vl(self, image: Image.Image, text: str) -> Iterator[dict[str, Any]]:
        """Context manager yielding VL forward kwargs (allows temp-file cleanup)."""
        yield self.prepare_vl(image, text)

    def run_forward(
        self,
        inputs: dict[str, Any],
        *,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Any:
        """Execute a raw forward pass on the underlying LM-head-bearing model.

        Subclasses whose top-level ``self.model`` does not directly expose
        ``logits`` (e.g. InternVL2, MiniGPT-4) override this method.
        """
        return self.model(
            **inputs,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

    @abstractmethod
    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        """Run a multimodal forward pass returning ``(hidden_states, attentions, input_ids)``."""

    @abstractmethod
    def forward_text(
        self,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        """Run a text-only forward pass returning ``(hidden_states, attentions, input_ids)``."""

    @abstractmethod
    def generate_vl(
        self,
        image: Image.Image,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        """Generate a greedy text completion given an image and prompt."""

    @abstractmethod
    def generate_text(
        self,
        text: str,
        max_new_tokens: int = 256,
    ) -> str:
        """Generate a greedy text completion given a text-only prompt."""

    def generate_caption(
        self,
        image: Image.Image,
        prompt: str | None = None,
        max_new_tokens: int = 200,
    ) -> str:
        """Generate an image description using ``generate_vl``."""
        cap_prompt = prompt or "Describe this image in detail."
        return self.generate_vl(image, cap_prompt, max_new_tokens=max_new_tokens)

    def generate_captions_batch(
        self,
        images: list[Image.Image],
        prompt: str | None = None,
        max_new_tokens: int = 200,
    ) -> list[str]:
        """Batch caption generation (sequential default; subclasses may override)."""
        return [
            self.generate_caption(img, prompt=prompt, max_new_tokens=max_new_tokens)
            for img in images
        ]

    # ── Token span helpers ─────────────────────────────────────────────────

    def get_image_token_span(
        self, input_ids: torch.Tensor
    ) -> tuple[int | None, int | None]:
        """Return ``(start, end)`` half-open index span of visual tokens in sequence."""
        return None, None

    def get_text_token_positions(self, input_ids: torch.Tensor) -> list[int]:
        """Return indices of non-image tokens in the expanded token sequence."""
        row = input_ids[0] if input_ids.dim() == 2 else input_ids
        seq_len = int(row.shape[0])
        img_start, img_end = self.get_image_token_span(input_ids)
        if img_start is None or img_end is None:
            return list(range(seq_len))
        return [i for i in range(seq_len) if i < img_start or i >= img_end]

    # ── Memory & diagnostics ───────────────────────────────────────────────

    def cleanup(self) -> None:
        """Release Python references and clear the CUDA allocator cache."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _print_diagnostics(self) -> None:
        print(f"\n  CUDA available    : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA device       : {torch.cuda.get_device_name(0)}")
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated() / 1024**3
            print(f"  VRAM total        : {total:.1f} GB")
            print(f"  VRAM allocated    : {allocated:.1f} GB")
        primary = self.device
        print(f"  Model device      : {primary}")
        print(f"  dtype             : {self.torch_dtype}")
        print(f"  num_hidden_layers : {self.num_layers}")
        print(f"  hidden_size       : {self.hidden_dim}")
