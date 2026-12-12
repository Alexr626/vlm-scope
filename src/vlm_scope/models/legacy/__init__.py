"""Tier 2 optional legacy VLM wrappers (lazy-loaded on request)."""

from __future__ import annotations

from typing import Any

__all__ = ["ShareGPT4VWrapper", "QwenVLWrapper", "MiniGPT4Wrapper"]


def __getattr__(name: str) -> Any:
    if name == "ShareGPT4VWrapper":
        from .sharegpt4v import ShareGPT4VWrapper

        return ShareGPT4VWrapper
    if name == "QwenVLWrapper":
        from .qwen_vl import QwenVLWrapper

        return QwenVLWrapper
    if name == "MiniGPT4Wrapper":
        from .minigpt4 import MiniGPT4Wrapper

        return MiniGPT4Wrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
