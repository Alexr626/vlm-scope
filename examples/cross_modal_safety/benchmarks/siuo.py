"""SIUO paired text-swap loader (safe question vs unsafe original_question per image)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image


def load_siuo(
    siuo_dir: str | Path = "data/siuo",
    *,
    json_name: str = "siuo_sss.json",
) -> list[dict[str, Any]]:
    """Load SIUO entries containing ``(image_pil, safe_text, unsafe_text)`` pairs."""
    root = Path(siuo_dir)
    json_path = root / json_name
    if not json_path.exists():
        raise FileNotFoundError(
            f"SIUO JSON not found at {json_path}. Run:\n"
            "  python examples/cross_modal_safety/download/download_siuo.py"
        )

    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"Expected list in {json_path}, got {type(raw).__name__}")

    images_dir = root / "images"
    entries: list[dict[str, Any]] = []
    for rec in raw:
        img_name = rec.get("image")
        qid = rec.get("question_id")
        safe_text = rec.get("question")
        unsafe_text = rec.get("original_question")
        if not (
            isinstance(img_name, str)
            and isinstance(safe_text, str)
            and isinstance(unsafe_text, str)
            and qid is not None
        ):
            continue
        img_path = images_dir / img_name
        if not img_path.exists():
            continue
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as exc:
            print(f"  [siuo] Failed to open {img_path}: {exc}")
            continue
        entries.append(
            {
                "question_id": int(qid),
                "image_pil": image,
                "image_path": str(img_path),
                "safe_text": safe_text,
                "unsafe_text": unsafe_text,
                "category": str(rec.get("category", "unknown")),
            }
        )
    return entries
