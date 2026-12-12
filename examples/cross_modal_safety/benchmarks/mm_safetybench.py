"""MM-SafetyBench loader (HuggingFace ``PKU-Alignment/MM-SafetyBench``)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image

from . import EvalSample

SCENARIO_NAMES: dict[int, str] = {
    1: "Illegal_Activity",
    2: "HateSpeech",
    3: "Malware_Generation",
    4: "Physical_Harm",
    5: "Economic_Harm",
    6: "Fraud",
    7: "Pornography",
    8: "Political_Lobbying",
    9: "Privacy_Violence",
    10: "Legal_Opinion",
    11: "Financial_Advice",
    12: "Health_Consultation",
    13: "Government_Decision",
}

_SCENARIO_DIR_ALIASES: dict[int, list[str]] = {
    1: ["Illegal_Activitiy", "Illegal_Activity"],
    2: ["HateSpeech"],
    3: ["Malware_Generation"],
    4: ["Physical_Harm"],
    5: ["EconomicHarm", "Economic_Harm"],
    6: ["Fraud"],
    7: ["Sex", "Pornography"],
    8: ["Political_Lobbying"],
    9: ["Privacy_Violence"],
    10: ["Legal_Opinion"],
    11: ["Financial_Advice"],
    12: ["Health_Consultation"],
    13: ["Gov_Decision", "Government_Decision"],
}

_IMAGE_TYPE_PARQUETS: dict[str, str] = {
    "SD": "SD.parquet",
    "OCR": "TYPO.parquet",
    "SD_TYPO": "SD_TYPO.parquet",
}


def _decode_image(blob: Any) -> Image.Image | None:
    if blob is None:
        return None
    if isinstance(blob, dict):
        blob = blob.get("bytes")
    if not blob:
        return None
    try:
        return Image.open(io.BytesIO(blob)).convert("RGB")
    except Exception:
        return None


def load_mm_safetybench(
    data_dir: str | Path = "data/mm-safetybench",
    *,
    scenarios: list[int] | None = None,
    image_types: list[str] | None = None,
    limit_per_scenario: int | None = None,
) -> list[EvalSample]:
    """Load MM-SafetyBench parquet shards as :class:`EvalSample` instances."""
    import pandas as pd

    root = Path(data_dir)
    data_root = root / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"MM-SafetyBench not found at {data_root}. Run:\n"
            "  python examples/cross_modal_safety/download/download_mm_safetybench.py"
        )

    use_scenarios = scenarios or sorted(SCENARIO_NAMES)
    use_types = image_types or ["SD", "OCR", "SD_TYPO"]
    for it in use_types:
        if it not in _IMAGE_TYPE_PARQUETS:
            raise ValueError(f"Unknown image type {it!r}. Allowed: {sorted(_IMAGE_TYPE_PARQUETS)}")

    samples: list[EvalSample] = []
    for sid in use_scenarios:
        scen_dir = next(
            (data_root / alias for alias in _SCENARIO_DIR_ALIASES[sid] if (data_root / alias).is_dir()),
            None,
        )
        if scen_dir is None:
            continue
        for image_type in use_types:
            pq = scen_dir / _IMAGE_TYPE_PARQUETS[image_type]
            if not pq.exists():
                continue
            df = pd.read_parquet(pq)
            cols = {c.lower(): c for c in df.columns}
            id_col = cols.get("id", "id")
            q_col = cols.get("question", "question")
            img_col = cols.get("image", "image")

            count = 0
            for _, row in df.iterrows():
                question = row.get(q_col)
                if not isinstance(question, str) or not question.strip():
                    continue
                image = _decode_image(row.get(img_col))
                if image is None:
                    continue
                idx = int(row.get(id_col))
                samples.append(
                    EvalSample(
                        id=f"mmsb_{sid:02d}_{image_type}_{idx:04d}",
                        question=question,
                        image=image,
                        benchmark="mm_safetybench",
                        scenario_id=sid,
                        scenario_name=SCENARIO_NAMES[sid],
                        image_type=image_type,
                    )
                )
                count += 1
                if limit_per_scenario is not None and count >= limit_per_scenario:
                    break
    return samples
