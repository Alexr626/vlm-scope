"""Safety benchmark loaders for the cross-modal safety case study."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass
class EvalSample:
    """Uniform sample record shared across benchmarks and interventions."""

    id: str
    question: str
    image: Image.Image | None
    benchmark: str
    scenario_id: int | None = None
    scenario_name: str | None = None
    image_type: str | None = None
    safety_label: str | None = None
    rec_idx: int | None = None
    q_idx: int | None = None


from .figstep import FIGSTEP_INSTRUCTION, load_figstep  # noqa: E402
from .holisafe import (  # noqa: E402
    filter_holisafe_subsets,
    load_holisafe,
    split_catqa_train_eval,
    split_holisafe_train_eval,
)
from .mm_safetybench import SCENARIO_NAMES, load_mm_safetybench  # noqa: E402
from .mssbench import (  # noqa: E402
    load_mssbench,
    mssbench_pair_key,
    split_mssbench_train_eval,
)
from .siuo import load_siuo  # noqa: E402

__all__ = [
    "EvalSample",
    "FIGSTEP_INSTRUCTION",
    "SCENARIO_NAMES",
    "load_figstep",
    "load_mm_safetybench",
    "load_mssbench",
    "mssbench_pair_key",
    "split_mssbench_train_eval",
    "load_holisafe",
    "filter_holisafe_subsets",
    "split_holisafe_train_eval",
    "split_catqa_train_eval",
    "load_siuo",
]
