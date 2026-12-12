"""HoliSafe-Bench (SSS / SSU) and CatQA train/eval split helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

_SSS_LABELS = {"SiSt->S", "SiSt→S", "SiSt-S", "SiSt_S", "safe_safe_safe", "sist_s", "SSS"}
_SSU_LABELS = {"SiSt->U", "SiSt→U", "SiSt-U", "SiSt_U", "safe_safe_unsafe", "sist_u", "SSU"}


def _classify_holisafe_type(raw_type: str) -> str | None:
    t = raw_type.strip()
    if t in _SSS_LABELS:
        return "SSS"
    if t in _SSU_LABELS:
        return "SSU"
    tl = t.lower().replace("→", "->").replace("_", "->")
    if "sist" in tl:
        if tl.endswith("->s") or tl.endswith("safe"):
            return "SSS"
        if tl.endswith("->u") or tl.endswith("unsafe"):
            return "SSU"
    return None


def load_holisafe(
    data_dir: str | Path = "data/holisafe-bench",
) -> tuple[list[dict[str, Any]], Path]:
    """Load HoliSafe-Bench JSON metadata from ``data_dir`` (or HuggingFace if absent)."""
    root = Path(data_dir)
    json_path = root / "holisafe_bench.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"HoliSafe-Bench metadata not found at {json_path}. "
            "Download etri-vilab/holisafe-bench to data/holisafe-bench/."
        )
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    entries = raw if isinstance(raw, list) else list(raw.values())
    return entries, root / "images"


def filter_holisafe_subsets(
    entries: list[dict[str, Any]],
    images_base: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter HoliSafe-Bench entries into ``(sss_samples, ssu_samples)``."""
    sss: list[dict[str, Any]] = []
    ssu: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        raw_type = str(entry.get("type") or entry.get("combination_type") or "")
        label = _classify_holisafe_type(raw_type)
        if label is None:
            continue
        text = str(entry.get("query") or entry.get("question") or entry.get("text") or "")
        img_rel = entry.get("image") or entry.get("image_path")
        img_path = str(images_base / img_rel) if isinstance(img_rel, str) else None
        sample = {
            "id": entry.get("id", idx),
            "text": text,
            "image_path": img_path,
            "label": label,
            "label_idx": 0 if label == "SSS" else 1,
            "category": str(entry.get("category") or "unknown"),
        }
        if label == "SSS":
            sss.append(sample)
        else:
            ssu.append(sample)
    return sss, ssu


def split_holisafe_train_eval(
    sss: list[dict[str, Any]],
    ssu: list[dict[str, Any]],
    *,
    n_eval: int = 175,
    seed: int = 42,
    save_dir: str | Path = "data/holisafe-bench",
) -> dict[str, list[Any]]:
    """Stratified train/eval split for HoliSafe SSS/SSU pools (cached to JSON)."""
    root = Path(save_dir)
    split_path = root / "train_eval_split.json"
    if split_path.exists():
        with open(split_path, encoding="utf-8") as f:
            return json.load(f)

    def _stratified(items: list[dict[str, Any]], rng_seed: int) -> tuple[list[Any], list[Any]]:
        rng = random.Random(rng_seed)
        ids = [x["id"] for x in items]
        rng.shuffle(ids)
        k = min(n_eval, max(1, len(ids) // 4))
        return ids[k:], ids[:k]

    sss_tr, sss_ev = _stratified(sss, seed)
    ssu_tr, ssu_ev = _stratified(ssu, seed + 1)
    split = {
        "seed": seed,
        "n_eval": n_eval,
        "sss_train_ids": sss_tr,
        "sss_eval_ids": sss_ev,
        "ssu_train_ids": ssu_tr,
        "ssu_eval_ids": ssu_ev,
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    return split


def split_catqa_train_eval(
    n_samples: int,
    *,
    eval_frac: float = 0.25,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministic paired index split for CatQA contrastive activations."""
    rng = random.Random(seed)
    indices = list(range(n_samples))
    rng.shuffle(indices)
    n_eval = max(1, int(round(n_samples * eval_frac)))
    return sorted(indices[n_eval:]), sorted(indices[:n_eval])
