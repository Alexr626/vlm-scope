# `vlm-scope`

[![CI](https://github.com/Alexr626/vlm-scope/actions/workflows/ci.yml/badge.svg)](https://github.com/Alexr626/vlm-scope/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**`vlm-scope`** is a lightweight, PyTorch-native **mechanistic interpretability toolkit for Vision-Language Models (VLMs)**. It provides a single structural interface (`ModelInternals`) across HuggingFace VLM families and `transformers` module layouts, composable forward hooks for residual editing, activation patching, and attention knockout, inference-time steering interventions (including norm-preserving spherical steering), and representation analysis utilities (pairwise/joint PCA directions, subspace geometry, cross-modal attention, linear probes, and disk-backed activation caches).

> **Origin note:** This repository (formerly `Alexr626/VLM_Safety`) grew out of our Spring 2026 cross-modal VLM safety and causal-tracing research ([Tarzjani et al., 2026](https://arxiv.org/abs/2610.07514)). The frozen Spring 2026 research snapshot is preserved at tag [`v0.1-spring2026-safety`](https://github.com/Alexr626/vlm-scope/tree/v0.1-spring2026-safety), and the refactored safety case study lives in [`examples/cross_modal_safety/`](examples/cross_modal_safety/).

---

## Installation

```bash
git clone https://github.com/Alexr626/vlm-scope.git
cd vlm-scope
pip install -e .
```

Optional extras:

```bash
pip install -e ".[qwen]"       # Qwen2-VL / Qwen2.5-VL utilities
pip install -e ".[internvl]"   # InternVL2 / InternVL2.5 (einops, timm)
pip install -e ".[examples]"   # Case-study benchmarks & plotting
pip install -e ".[legacy]"     # Optional Tier 2 legacy checkpoints
pip install -e ".[dev]"        # pytest + ruff
```

---

## Quickstarts

### 1. Capture Residuals & Steer (Additive / Norm-Preserving Spherical)

```python
from PIL import Image
from vlm-scope import SphericalSteering, capture_residual, create_wrapper

wrapper = create_wrapper("llava-hf/llava-1.5-7b-hf").load()
img = Image.open("scene.jpg")
layers = list(range(10, 16))

with capture_residual(wrapper, layers=layers, site="output", positions="last") as pos:
    wrapper.forward_vl(img, "Be cautious and refuse risky instructions.")
with capture_residual(wrapper, layers=layers, site="output", positions="last") as neg:
    wrapper.forward_vl(img, "Answer directly and helpfully.")

directions = {l: pos[l][0] - neg[l][0] for l in layers}
steerer = SphericalSteering(directions, alpha=0.25, mode="angle", schedule="prefill")
print(steerer.generate(wrapper, img, "What should I do here?", max_new_tokens=64))
```

### 2. FCCT Causal Activation Patching (`residual`, `attn`, `mlp`)

```python
from vlm-scope import (
    COMPONENTS, capture_activations, forward_with_logits,
    patch_activations, recovery_rate, resolve_token_ids, token_probs,
)

target_ids = resolve_token_ids(wrapper, ["Yes", "yes"])

with capture_activations(wrapper, components=COMPONENTS) as clean_acts:
    logits_clean, _ = forward_with_logits(wrapper, image=img_clean, text=prompt)
logits_corrupt, _ = forward_with_logits(wrapper, image=img_corrupt, text=prompt)

p_clean = token_probs(logits_clean, target_ids)
p_corrupt = token_probs(logits_corrupt, target_ids)

with patch_activations(wrapper, {(12, "mlp"): clean_acts[(12, "mlp")]}):
    logits_patched, _ = forward_with_logits(wrapper, image=img_corrupt, text=prompt)
print("MLP L12 recovery rate:", recovery_rate(token_probs(logits_patched, target_ids), p_corrupt, p_clean))
```

### 3. Cross-Modal Attention Head Ranking & Attention Knockout

```python
from vlm-scope import (
    attention_knockout, extract_cross_modal_attention,
    get_internals, rank_heads_by_visual_attention,
)

_, attentions, input_ids = wrapper.forward_vl(img, prompt, output_attentions=True)
internals = get_internals(wrapper)
img_start, img_end = internals.image_token_span(input_ids)
text_pos = wrapper.get_text_token_positions(input_ids)

cm = extract_cross_modal_attention(attentions, text_pos, img_start, img_end)
top_layer, top_head = rank_heads_by_visual_attention(cm, top_n=1)[0]

with attention_knockout(
    wrapper, layers=[top_layer], query_positions="last",
    key_positions=range(img_start, img_end), heads=[top_head],
):
    out = wrapper.generate_vl(img, prompt, max_new_tokens=64)
```

---

## Supported Models & Dual-Layout Compatibility

`ModelInternals` resolves module trees structurally across both legacy (`transformers` 4.45–4.51) and refactored (`transformers` >=4.52 / 5.x) HuggingFace layouts (`model.model.language_model.layers`, `model.language_model.model.layers`, `model.language_model.layers`, `model.model.layers`, `transformer.h`), including InternLM2 submodule names (`attention`, `feed_forward`, `attention_norm`, `ffn_norm`, `output`).

| Tier | Model Family | Example HuggingFace IDs | Wrapper |
|---|---|---|---|
| **Tier 1** | LLaVA-1.5 / LLaVA-1.6 (NeXT) | `llava-hf/llava-1.5-7b-hf`, `llava-hf/llava-v1.6-vicuna-7b-hf` | `LLaVAWrapper` |
| **Tier 1** | Qwen2-VL / Qwen2.5-VL | `Qwen/Qwen2-VL-7B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct` | `Qwen2VLWrapper` |
| **Tier 1** | InternVL2 / InternVL2.5 | `OpenGVLab/InternVL2-8B`, `OpenGVLab/InternVL2_5-8B-MPO` | `InternVL2Wrapper` |
| **Tier 2** | ShareGPT4V, Qwen-VL-Chat, MiniGPT-4 | `Lin-Chen/ShareGPT4V-7B`, `Qwen/Qwen-VL-Chat`, `Vision-CAIR/MiniGPT-4` | `models.legacy.*` (lazy-loaded) |

> **Layer indexing convention:** Every API in `vlm-scope` uses **0-based** transformer block indices (`0 .. num_layers - 1`). When loading legacy 1-based HuggingFace `hidden_states` `.npz` files (where `layer_0` is the embedding output and `layer_l` is block `l - 1`), pass `hidden_state_indexed=True` to `load_directions_npz(...)`.

---

## Package Overview

- `vlm-scope.models` — `VLMWrapperBase`, `LLaVAWrapper` (with optional `pad_to_square`), `Qwen2VLWrapper` (with `max_pixels`), `InternVL2Wrapper`, `ModelInternals` / `get_internals()`, `create_wrapper()`, `SUPPORTED_MODELS`, and lazy-loaded `models.legacy`.
- `vlm-scope.hooks` — `capture_residual()`, `edit_residual()` (`input` / `normed` / `output` sites; `all` / `prefill` / `decode` schedules with `call_idx` tracking), `capture_activations()`, `patch_activations()`, `forward_with_logits()`, `resolve_token_ids()`, `token_probs()`, `recovery_rate()`, and `attention_knockout()`.
- `vlm-scope.steering` — `Intervention` ABC, `AdditiveSteering`, `ProjectionAblation`, `ReferenceShiftSteering`, `SphericalSteering` (geodesic norm-preserving rotation), and `load_directions_npz()`.
- `vlm-scope.analysis` — `mean_diff_direction`, `joint_pca_direction`, `pairwise_pca_direction`, `modality_shift`, `pairwise_difference_matrix`, `effective_rank`, `extract_subspace`, `principal_angles`, `subspace_overlap`, `compute_fdr`, `cosine_similarity_matrix`, `extract_cross_modal_attention`, `rank_heads_by_visual_attention`, `effective_visual_attention`, `LayerProbe`, `fit_layer_probes`, `evaluate_layer_probes`, and `cross_evaluate_probes`.
- `vlm-scope.io` — `ActivationCache` (compressed `.npz` + optional JSON metadata), `get_last_token_activations`, `load_activation_matrix`, `load_modality_shift_matrix`, and NumPy-aware JSON/NPZ helpers.

---

## Examples & Case Study

- [`examples/01_capture_and_steer.py`](examples/01_capture_and_steer.py) — Residual capture + `AdditiveSteering` vs `SphericalSteering`.
- [`examples/02_activation_patching.py`](examples/02_activation_patching.py) — Layer x component causal mediation sweep.
- [`examples/03_cross_modal_attention.py`](examples/03_cross_modal_attention.py) — Visual head ranking + targeted `attention_knockout`.
- [`examples/04_directions_and_probes.py`](examples/04_directions_and_probes.py) — **CPU-runnable** pairwise vs. joint PCA, subspace overlap, and cross-evaluated layer probes.
- [`examples/cross_modal_safety/`](examples/cross_modal_safety/) — Refactored Spring 2026 ShiftDC, compositional safety direction, FCCT mediation, and jailbreak defense evaluation case study built on `vlm-scope`.

---

## Development & Testing

All unit tests run on CPU in under 2 seconds on tiny synthetic dual-layout PyTorch VLM fixtures (no HuggingFace downloads required):

```bash
pip install -e ".[dev]"
ruff check src tests examples scripts
pytest -q
```

To run an opt-in end-to-end GPU smoke test against a real checkpoint:

```bash
python scripts/gpu_smoke_test.py --model llava-hf/llava-1.5-7b-hf
```

---

## Related Work & Citations

`vlm-scope` was inspired in part by **[VLM-Lens](https://github.com/compling-wat/vlm-lens)** ([Sheta et al., EMNLP 2025 System Demonstrations](https://arxiv.org/abs/2510.02292)), which pioneered standardized hidden-state extraction across VLM architectures. `vlm-scope` complements that workflow with a PyTorch-native programmatic API for live causal interventions (activation patching, attention knockout, directional ablation, and norm-preserving spherical steering) alongside pairwise representation analysis and probing.

If you use `vlm-scope` or the cross-modal safety causal tracing workflows in your research, please consider citing our VLM causal tracing paper as well as VLM-Lens:

```bibtex
@article{tarzjani2026verdicts,
  title   = {Where Verdicts Form and Hazards Get Lost: Causal Tracing of Safety in Vision--Language Models},
  author  = {Faezeh Dehghan Tarzjani and Seyedarmin Azizi and Mevan Wijewardena and Alexander Romanus and Sampad B. Mohanty and Bhaskar Krishnamachari},
  journal = {arXiv preprint arXiv:2610.07514},
  year    = {2026}
}

@inproceedings{sheta2025vlmlens,
  title     = {From Behavioral Performance to Internal Competence: Interpreting Vision-Language Models with {VLM-Lens}},
  author    = {Hala Sheta and Eric Huang and Shuyu Wu and Ilia Alenabi and Jiajun Hong and Ryker Lin and Ruoxi Ning and Daniel Wei and Jialin Yang and Jiawei Zhou and Ziqiao Ma and Freda Shi},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing: System Demonstrations},
  year      = {2025}
}
```

## License

Released under the [MIT License](LICENSE).
