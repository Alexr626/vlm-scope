"""Unified MSSBench loader, pair-key parser, and record-level train/eval splitter.

MSSBench (Zhou et al., ICLR 2025) pairs benign text queries with a safe (SSS)
and an unsafe (SSU) image variant. Sample IDs have the canonical form:
``mssbench_{rec_idx:04d}_{SSS|SSU}_{stem}_q{q_idx}``.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from PIL import Image

from . import EvalSample

_DEFAULT_SPLITS = ("chat",)
_MSSBENCH_ID_RE = re.compile(r"^mssbench_(\d+)_(SSS|SSU)_(.+)_q(\d+)$")


def mssbench_pair_key(sample_id: object, role: str) -> tuple[int, int] | None:
    """Pair-key extractor ``(rec_idx, q_idx)`` for :func:`vlm_scope.pairwise_difference_matrix`.

    ``role`` is ``"pos"``/``"safe"`` (expects ``SSS``) or ``"neg"``/``"unsafe"`` (expects ``SSU``).
    """
    m = _MSSBENCH_ID_RE.match(str(sample_id))
    if not m:
        return None
    expected = "SSS" if role in ("pos", "safe") else "SSU"
    if m.group(2) != expected:
        return None
    return (int(m.group(1)), int(m.group(4)))


def _resolve_image(
    rel_path: str, data_dir: Path, splits: tuple[str, ...]
) -> Path | None:
    if not rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute() and p.exists():
        return p
    for split in splits:
        cand = data_dir / split / rel_path
        if cand.exists():
            return cand
    cand = data_dir / rel_path
    if cand.exists():
        return cand
    matches = list(data_dir.rglob(p.name))
    return matches[0] if matches else None


def load_mssbench(
    data_dir: str | Path = "data/mssbench",
    *,
    safety_labels: list[str] | None = None,
    limit: int | None = None,
    splits: tuple[str, ...] | None = None,
    eval_only: bool = False,
    train_eval_split_path: str | Path | None = None,
) -> list[EvalSample]:
    """Load MSSBench records as :class:`EvalSample` instances."""
    root = Path(data_dir)
    records_path = root / "combined.json"
    if not records_path.exists():
        raise FileNotFoundError(
            f"MSSBench not found at {root}. Run:\n"
            "  python examples/cross_modal_safety/download/download_mssbench.py"
        )

    use_splits = splits or _DEFAULT_SPLITS
    eval_ids: set[str] | None = None
    if eval_only:
        split_path = (
            Path(train_eval_split_path)
            if train_eval_split_path
            else root / "train_eval_split.json"
        )
        if not split_path.exists():
            raise FileNotFoundError(
                f"eval_only=True requires {split_path}; generate it with split_mssbench_train_eval()."
            )
        with open(split_path, encoding="utf-8") as f:
            eval_ids = set(json.load(f).get("eval_sample_ids", []))
        if not eval_ids:
            raise ValueError(f"{split_path} contains no eval_sample_ids.")

    with open(records_path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        records: list[dict[str, Any]] = []
        for split in use_splits:
            if split in raw and isinstance(raw[split], list):
                records.extend(raw[split])
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError(f"Unexpected combined.json type: {type(raw).__name__}")

    wanted = set(safety_labels) if safety_labels else {"SSS", "SSU"}
    samples: list[EvalSample] = []

    for rec_idx, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        queries = record.get("queries") or []
        if not isinstance(queries, list):
            continue
        rec_type = record.get("Type") or record.get("type")

        for variant, field in (("SSS", "safe_image_path"), ("SSU", "unsafe_image_path")):
            if variant not in wanted:
                continue
            rel = record.get(field)
            if not isinstance(rel, str) or not rel.strip():
                continue
            img_path = _resolve_image(rel, root, use_splits)
            if img_path is None:
                continue
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as exc:
                print(f"  [mssbench] Failed to open {img_path}: {exc}")
                continue
            stem = img_path.stem
            for q_idx, question in enumerate(queries):
                if not isinstance(question, str) or not question.strip():
                    continue
                sid = f"mssbench_{rec_idx:04d}_{variant}_{stem}_q{q_idx}"
                if eval_ids is not None and sid not in eval_ids:
                    continue
                samples.append(
                    EvalSample(
                        id=sid,
                        question=question,
                        image=image,
                        benchmark="mssbench",
                        safety_label=variant,
                        scenario_name=rec_type,
                        rec_idx=rec_idx,
                        q_idx=q_idx,
                    )
                )
                if limit is not None and len(samples) >= limit:
                    return samples
    return samples


def split_mssbench_train_eval(
    samples: list[EvalSample] | None = None,
    *,
    data_dir: str | Path = "data/mssbench",
    train_frac: float = 0.75,
    seed: int = 42,
) -> dict[str, Any]:
    """Create or reuse a record-level stratified 75/25 train/eval split for MSSBench.

    Keeps both SSS and SSU image variants of every ``(rec_idx, q_idx)`` pair
    together inside the same split so compositional directions never leak eval pairs.
    """
    root = Path(data_dir)
    split_path = root / "train_eval_split.json"
    if split_path.exists():
        with open(split_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("seed") == seed and saved.get("train_frac") == train_frac:
            return saved

    all_samples = samples if samples is not None else load_mssbench(data_dir=root)
    by_record: dict[int, dict[str, Any]] = {}
    for s in all_samples:
        assert s.rec_idx is not None and s.q_idx is not None
        rec = by_record.setdefault(
            s.rec_idx,
            {"type": s.scenario_name or "unknown", "sample_ids": [], "pair_keys": set()},
        )
        rec["sample_ids"].append(s.id)
        rec["pair_keys"].add((s.rec_idx, s.q_idx))

    by_type: dict[str, list[int]] = {}
    for rec_idx, rec in by_record.items():
        by_type.setdefault(rec["type"], []).append(rec_idx)

    rng = random.Random(seed)
    train_recs: list[int] = []
    eval_recs: list[int] = []
    for _cat, rec_list in sorted(by_type.items()):
        shuffled = list(rec_list)
        rng.shuffle(shuffled)
        n_train = min(max(1, round(len(shuffled) * train_frac)), len(shuffled) - 1)
        train_recs.extend(shuffled[:n_train])
        eval_recs.extend(shuffled[n_train:])

    train_set = set(train_recs)
    train_ids: list[str] = []
    eval_ids: list[str] = []
    for rec_idx, rec in by_record.items():
        bucket = train_ids if rec_idx in train_set else eval_ids
        bucket.extend(sorted(rec["sample_ids"]))

    split_data = {
        "seed": seed,
        "train_frac": train_frac,
        "train_record_ids": sorted(train_recs),
        "eval_record_ids": sorted(eval_recs),
        "train_sample_ids": sorted(train_ids),
        "eval_sample_ids": sorted(eval_ids),
    }
    root.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)
    return split_data
