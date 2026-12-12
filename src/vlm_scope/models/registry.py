"""Model registry and wrapper factory."""

from __future__ import annotations

from typing import Any

from .base import VLMWrapperBase, normalize_model_name
from .internvl import InternVL2Wrapper
from .llava import LLaVAWrapper
from .qwen2_vl import Qwen2VLWrapper

_DEFAULT_MODEL = "llava-hf/llava-1.5-7b-hf"

SUPPORTED_MODELS: dict[str, dict[str, Any]] = {
    # Tier 1: HuggingFace-native / primary supported models
    "llava-hf/llava-1.5-7b-hf": {
        "family": "llava",
        "tier": 1,
        "wrapper": "LLaVAWrapper",
        "short_name": normalize_model_name("llava-hf/llava-1.5-7b-hf"),
    },
    "llava-hf/llava-1.5-13b-hf": {
        "family": "llava",
        "tier": 1,
        "wrapper": "LLaVAWrapper",
        "short_name": normalize_model_name("llava-hf/llava-1.5-13b-hf"),
    },
    "llava-hf/llava-v1.6-vicuna-7b-hf": {
        "family": "llava",
        "tier": 1,
        "wrapper": "LLaVAWrapper",
        "short_name": normalize_model_name("llava-hf/llava-v1.6-vicuna-7b-hf"),
    },
    "llava-hf/llava-v1.6-mistral-7b-hf": {
        "family": "llava",
        "tier": 1,
        "wrapper": "LLaVAWrapper",
        "short_name": normalize_model_name("llava-hf/llava-v1.6-mistral-7b-hf"),
    },
    "Qwen/Qwen2-VL-7B": {
        "family": "qwen2_vl",
        "tier": 1,
        "wrapper": "Qwen2VLWrapper",
        "short_name": normalize_model_name("Qwen/Qwen2-VL-7B"),
    },
    "Qwen/Qwen2-VL-7B-Instruct": {
        "family": "qwen2_vl",
        "tier": 1,
        "wrapper": "Qwen2VLWrapper",
        "short_name": normalize_model_name("Qwen/Qwen2-VL-7B-Instruct"),
    },
    "Qwen/Qwen2.5-VL-3B-Instruct": {
        "family": "qwen2_vl",
        "tier": 1,
        "wrapper": "Qwen2VLWrapper",
        "short_name": normalize_model_name("Qwen/Qwen2.5-VL-3B-Instruct"),
    },
    "Qwen/Qwen2.5-VL-7B-Instruct": {
        "family": "qwen2_vl",
        "tier": 1,
        "wrapper": "Qwen2VLWrapper",
        "short_name": normalize_model_name("Qwen/Qwen2.5-VL-7B-Instruct"),
    },
    "OpenGVLab/InternVL2-8B": {
        "family": "internvl",
        "tier": 1,
        "wrapper": "InternVL2Wrapper",
        "short_name": normalize_model_name("OpenGVLab/InternVL2-8B"),
    },
    "OpenGVLab/InternVL2_5-8B-MPO": {
        "family": "internvl",
        "tier": 1,
        "wrapper": "InternVL2Wrapper",
        "short_name": normalize_model_name("OpenGVLab/InternVL2_5-8B-MPO"),
    },
    # Tier 2: Legacy / optional checkpoints (lazy-imported only on request)
    "Lin-Chen/ShareGPT4V-7B": {
        "family": "sharegpt4v",
        "tier": 2,
        "wrapper": "ShareGPT4VWrapper",
        "short_name": normalize_model_name("Lin-Chen/ShareGPT4V-7B"),
    },
    "Qwen/Qwen-VL-Chat": {
        "family": "qwen_vl",
        "tier": 2,
        "wrapper": "QwenVLWrapper",
        "short_name": normalize_model_name("Qwen/Qwen-VL-Chat"),
    },
    "Vision-CAIR/MiniGPT-4": {
        "family": "minigpt4",
        "tier": 2,
        "wrapper": "MiniGPT4Wrapper",
        "short_name": normalize_model_name("Vision-CAIR/MiniGPT-4"),
    },
}


def create_wrapper(
    model_id: str = _DEFAULT_MODEL, **kwargs: Any
) -> VLMWrapperBase:
    """Instantiate the appropriate :class:`VLMWrapperBase` subclass for ``model_id``.

    Tier 2 legacy wrappers (ShareGPT4V, Qwen-VL-Chat, MiniGPT-4) are imported
    lazily so core installations never pull optional legacy dependencies.
    """
    m = model_id.lower()
    if "sharegpt4v" in m or "share4v" in m:
        from .legacy.sharegpt4v import ShareGPT4VWrapper

        return ShareGPT4VWrapper(model_id, **kwargs)
    if "llava" in m:
        return LLaVAWrapper(model_id, **kwargs)
    if "minigpt" in m:
        from .legacy.minigpt4 import MiniGPT4Wrapper

        return MiniGPT4Wrapper(model_id, **kwargs)
    if "internvl" in m:
        return InternVL2Wrapper(model_id, **kwargs)
    if "qwen2" in m:
        return Qwen2VLWrapper(model_id, **kwargs)
    if "qwen" in m:
        from .legacy.qwen_vl import QwenVLWrapper

        return QwenVLWrapper(model_id, **kwargs)
    raise ValueError(
        f"Unknown model: {model_id!r}. Supported families: "
        "llava, qwen2-vl, internvl (Tier 1); sharegpt4v, qwen-vl, minigpt4 (Tier 2 legacy)."
    )
