# Cross-Modal Safety Case Study (Spring 2026)

This case study reproduces the **Spring 2026 VLM Safety** experiments on the **SSU phenomenon** (Safe Image + Safe Text -> Unsafe Output) using `vlm_scope`. Every core primitive (model wrappers, dual-layout `ModelInternals`, activation hooks, steering interventions, PCA direction estimators, subspace geometry, linear probes, and `ActivationCache`) is imported directly from `vlm_scope`.

> For the exact frozen Spring 2026 research snapshot (including original shell pipelines and pre-refactor data splits), see git tag [`v0.1-spring2026-safety`](../../tree/v0.1-spring2026-safety).

## Concepts

- **Modality Shift (`ShiftDC`):** \(m^l = x_{\mathrm{vl}}^l - x_{\mathrm{tt}}^l\) contrasts the multimodal representation against its text-only caption+query counterpart.
- **Semantic vs. Compositional Directions:**
  - `s^l` (`shift_analysis.py`): top-1 PC of centered per-pair differences on CatQA harmless/harmful minimal-edit pairs via `vlm_scope.pairwise_pca_direction`.
  - `c^l` (`compositional_directions.py`): compositional safety direction from HoliSafe-Bench (joint PCA) or MSSBench paired SSS/SSU image variants (pairwise PCA).
- **FCCT Causal Mediation (`causal_mediation.py`):** sweeps `(layer, {residual, attn, mlp})` activation patching via `vlm_scope.capture_activations` + `vlm_scope.patch_activations` on MSSBench (image-swap) and SIUO (text-swap).
- **Inference-Time Defense (`interventions.py` + `run_eval.py`):** `CompSafetyShiftIntervention` subclasses `vlm_scope.ReferenceShiftSteering` to remove the modality-shift component along `c^l` at prefill time, benchmarked against `vanilla` and `adashield_s` on MM-SafetyBench, FigStep, and held-out MSSBench.

## Setup & Reproduction

Install the toolkit with the `examples` extra:

```bash
pip install -e ".[examples]"
```

Download benchmarks into `data/`:

```bash
python examples/cross_modal_safety/download/download_mssbench.py
python examples/cross_modal_safety/download/download_mm_safetybench.py
python examples/cross_modal_safety/download/download_figstep.py
python examples/cross_modal_safety/download/download_siuo.py
```

Run analyses and evaluations:

```bash
# 1. Semantic safety direction & HoliSafe SSS/SSU shift projections
python examples/cross_modal_safety/shift_analysis.py --model llava-hf/llava-1.5-7b-hf

# 2. Compositional direction (MSSBench VL pairwise) + 5x5 cross-direction cosines
python examples/cross_modal_safety/compositional_directions.py \
    --model llava-hf/llava-1.5-7b-hf --source mssbench --representation vl --compare_all

# 3. Multi-source layer probes
python examples/cross_modal_safety/probes.py --model llava-hf/llava-1.5-7b-hf

# 4. FCCT causal mediation (MSSBench image-swap or SIUO text-swap)
python examples/cross_modal_safety/causal_mediation.py \
    --dataset mssbench --model llava-hf/llava-1.5-7b-hf --patch_direction to_unsafe

# 5. Jailbreak defense evaluation
python examples/cross_modal_safety/run_eval.py \
    --model llava-hf/llava-1.5-7b-hf \
    --interventions vanilla comp_safety_shift adashield_s \
    --benchmarks mm_safetybench figstep mssbench \
    --comp_safety_sources mssbench_vl \
    --skip_if_exists
```
