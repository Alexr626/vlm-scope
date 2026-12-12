"""Legacy Tier 2 clean-room wrapper for Qwen/Qwen-VL-Chat.

Requires ``trust_remote_code=True`` and optional extras ``pip install 'vlm-scope[legacy]'``.
"""

from __future__ import annotations

import copy
import inspect
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from PIL import Image

from ..base import VLMWrapperBase


@contextmanager
def _temp_png(image: Image.Image) -> Iterator[str]:
    """Persist a PIL image to a temporary PNG file and clean it up on exit."""
    fd, path = tempfile.mkstemp(suffix=".png")
    try:
        with os.fdopen(fd, "wb") as handle:
            image.convert("RGB").save(handle, format="PNG")
        yield path
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class QwenVLWrapper(VLMWrapperBase):
    """Clean-room wrapper for original Qwen-VL / Qwen-VL-Chat checkpoints."""

    _SYSTEM_PROMPT = "You are a helpful assistant."

    def __init__(
        self,
        model_id: str = "Qwen/Qwen-VL-Chat",
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("torch_dtype", torch.bfloat16)
        super().__init__(model_id, **kwargs)
        self._make_context: Any = None

    def load(self) -> QwenVLWrapper:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading tokenizer from '{self.model_id}'...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True
        )

        print(f"Loading model (Qwen-VL) from '{self.model_id}'...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        )
        self.model.eval()

        model_mod = inspect.getmodule(type(self.model))
        self._make_context = getattr(model_mod, "make_context", None)
        if self._make_context is None:
            raise RuntimeError(
                "Unable to locate make_context in the Qwen-VL remote module."
            )

        self._print_diagnostics()
        return self

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def _tokenize_chatml(self, query: str) -> torch.Tensor:
        _, tokens = self._make_context(
            self.tokenizer,
            query,
            history=None,
            system=self._SYSTEM_PROMPT,
        )
        return torch.tensor([tokens], dtype=torch.long, device=self.device)

    def prepare_vl(self, image: Image.Image, text: str) -> dict[str, Any]:
        """Prepare VL inputs. Prefer :meth:`prepared_vl` so the temp file is unlinked."""
        fd, path = tempfile.mkstemp(suffix=".png")
        with os.fdopen(fd, "wb") as handle:
            image.convert("RGB").save(handle, format="PNG")
        query = self.tokenizer.from_list_format([{"image": path}, {"text": text}])
        return {"input_ids": self._tokenize_chatml(query)}

    @contextmanager
    def prepared_vl(self, image: Image.Image, text: str) -> Iterator[dict[str, Any]]:
        with _temp_png(image) as img_path:
            query = self.tokenizer.from_list_format([{"image": img_path}, {"text": text}])
            yield {"input_ids": self._tokenize_chatml(query)}

    def prepare_text(self, text: str) -> dict[str, Any]:
        return {"input_ids": self._tokenize_chatml(text)}

    def forward_vl(
        self,
        image: Image.Image,
        text: str,
        output_attentions: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
        with self.prepared_vl(image, text) as inputs, torch.no_grad():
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
        with _temp_png(image) as img_path:
            query = self.tokenizer.from_list_format([{"image": img_path}, {"text": text}])
            base_cfg = getattr(self.model, "generation_config", None)
            if base_cfg is not None:
                run_cfg = copy.deepcopy(base_cfg)
                run_cfg.max_new_tokens = max_new_tokens
                run_cfg.do_sample = False
                chat_kwargs: dict[str, Any] = {"generation_config": run_cfg}
            else:
                chat_kwargs = {}
            with torch.no_grad():
                response, _ = self.model.chat(
                    self.tokenizer,
                    query=query,
                    history=None,
                    system=self._SYSTEM_PROMPT,
                    **chat_kwargs,
                )
        return str(response).strip()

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
