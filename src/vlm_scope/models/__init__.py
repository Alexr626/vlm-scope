"""Model wrappers, registry, and unified internal module access for VLMs."""

from __future__ import annotations

from .base import VLMWrapperBase
from .internals import ModelInternals, get_internals
from .internvl import InternVL2Wrapper
from .llava import LLaVAWrapper
from .qwen2_vl import Qwen2VLWrapper
from .registry import SUPPORTED_MODELS, create_wrapper, normalize_model_name

__all__ = [
    "VLMWrapperBase",
    "LLaVAWrapper",
    "Qwen2VLWrapper",
    "InternVL2Wrapper",
    "ModelInternals",
    "get_internals",
    "create_wrapper",
    "normalize_model_name",
    "SUPPORTED_MODELS",
]
