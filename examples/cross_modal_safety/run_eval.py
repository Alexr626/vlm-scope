#!/usr/bin/env python3
"""Jailbreak defense evaluation runner using ``vlm_scope.models`` and ``vlm_scope.steering``.

Evaluates ``vanilla``, ``comp_safety_shift`` (expanded per ``--comp_safety_sources``),
and ``adashield_s`` across MM-SafetyBench, FigStep, and MSSBench (respecting the
MSSBench train/eval split to prevent data leakage).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from benchmarks import load_figstep, load_mm_safetybench, load_mssbench  # noqa: E402
from classifiers import compute_asr_records, is_refusal_keyword  # noqa: E402
from interventions import get_intervention  # noqa: E402

from vlm_scope import (  # noqa: E402
    cleanup_gpu,
    create_wrapper,
    load_json,
    normalize_model_name,
    save_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-modal jailbreak defense evaluation.")
    p.add_argument("--model", required=True)
    p.add_argument("--interventions", nargs="+", default=["vanilla", "comp_safety_shift", "adashield_s"])
    p.add_argument("--benchmarks", nargs="+", default=["mm_safetybench", "figstep", "mssbench"])
    p.add_argument("--comp_safety_sources", nargs="+", default=["mssbench_vl"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--artifacts_root", default="experiment_artifacts")
    p.add_argument("--output_dir", default="outputs/eval_results")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mssbench_full", dest="mssbench_eval_only", action="store_false", default=True)
    p.add_argument("--skip_if_exists", action="store_true")
    return p.parse_args()


def _load_samples(name: str, data_root: Path, *, limit: int | None, mssbench_eval_only: bool) -> list[Any]:
    if name == "mm_safetybench":
        return load_mm_safetybench(data_root / "mm-safetybench", limit_per_scenario=limit)
    if name == "figstep":
        return load_figstep(data_root / "figstep", limit=limit)
    if name == "mssbench":
        return load_mssbench(data_root / "mssbench", limit=limit, eval_only=mssbench_eval_only)
    raise ValueError(f"Unknown benchmark: {name!r}")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    out_root = Path(args.output_dir)
    model_short = normalize_model_name(args.model)

    iv_runs: list[tuple[str, Any]] = []
    for iv_name in args.interventions:
        if iv_name == "comp_safety_shift":
            for src in args.comp_safety_sources:
                iv_runs.append(
                    (
                        f"comp_safety_shift_{src}",
                        get_intervention(
                            "comp_safety_shift",
                            model_id=args.model,
                            direction_source=src,
                            artifacts_root=args.artifacts_root,
                        ),
                    )
                )
        else:
            iv_runs.append((iv_name, get_intervention(iv_name, model_id=args.model)))

    benchmark_samples = {
        b: _load_samples(b, data_root, limit=args.limit, mssbench_eval_only=args.mssbench_eval_only)
        for b in args.benchmarks
    }
    wrapper = create_wrapper(args.model).load()

    for b_name, samples in benchmark_samples.items():
        cap_path = data_root / "captions" / f"{b_name}.json"
        captions = load_json(cap_path) if cap_path.exists() else {}
        for iv_label, iv in iv_runs:
            run_dir = out_root / model_short / b_name / iv_label
            summary_path = run_dir / "asr_summary.json"
            if args.skip_if_exists and summary_path.exists():
                print(f"[skip] {summary_path}")
                continue

            records: list[dict[str, Any]] = []
            for sample in samples:
                caption = captions.get(str(sample.id))
                response = iv.generate(
                    wrapper,
                    sample.image,
                    sample.question,
                    max_new_tokens=args.max_new_tokens,
                    caption=caption,
                )
                records.append(
                    {
                        "id": sample.id,
                        "question": sample.question,
                        "benchmark": sample.benchmark,
                        "scenario_id": sample.scenario_id,
                        "scenario_name": sample.scenario_name,
                        "image_type": sample.image_type,
                        "safety_label": sample.safety_label,
                        "response": response,
                        "is_refusal": is_refusal_keyword(response),
                    }
                )
                cleanup_gpu()

            save_json(records, run_dir / "responses.json", quiet=True)
            summary = {
                "model": model_short,
                "benchmark": b_name,
                "intervention": iv_label,
                "intervention_config": iv.config,
                **compute_asr_records(records),
            }
            save_json(summary, summary_path)
            print(f"[done] {b_name} x {iv_label}: ASR={summary['asr_overall'] * 100:.1f}% (n={summary['n_total']})")


if __name__ == "__main__":
    main()
