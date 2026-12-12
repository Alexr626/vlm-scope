"""FCCT-style activation capture, patching, logit inspection, and recovery metrics.

Works uniformly across all Tier 1 and legacy VLMs (and synthetic PyTorch fixtures)
via :class:`~vlm_scope.models.ModelInternals`, supporting the three standard
transformer decomposition components:
  - ``"residual"`` (alias ``"hidden_state"``): block output after residual add
  - ``"attn"``: self-attention submodule output (pre-residual-add)
  - ``"mlp"``: MLP/FFN submodule output (pre-residual-add)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from PIL import Image

from vlm_scope.models.base import VLMWrapperBase
from vlm_scope.models.internals import ModelInternals, get_internals

from .residual import (
    PositionSpec,
    _extract_hidden,
    _replace_hidden,
    _should_fire,
    _slice_positions,
    _validate_site_schedule,
    _write_positions,
)

COMPONENTS: tuple[str, str, str] = ("residual", "attn", "mlp")
_COMPONENT_ALIASES: dict[str, str] = {"hidden_state": "residual"}


def _canonical_component(component: str) -> str:
    canon = _COMPONENT_ALIASES.get(component, component)
    if canon not in COMPONENTS:
        raise ValueError(
            f"Unknown component {component!r}. Expected one of {COMPONENTS} "
            f"(or alias 'hidden_state')."
        )
    return canon


def _module_for_component(internals: ModelInternals, layer_idx: int, component: str) -> torch.nn.Module:
    canon = _canonical_component(component)
    if canon == "residual":
        return internals.layer(layer_idx)
    if canon == "attn":
        return internals.attn(layer_idx)
    return internals.mlp(layer_idx)


@contextmanager
def capture_activations(
    model_or_wrapper: Any,
    *,
    layers: Sequence[int] | None = None,
    components: Sequence[str] = COMPONENTS,
    positions: PositionSpec = "last",
    schedule: str = "prefill",
    to_cpu: bool = True,
    dtype: torch.dtype | None = torch.float32,
) -> Iterator[dict[tuple[int, str], torch.Tensor]]:
    """Capture activations across ``(layer, component)`` cells during a forward pass.

    Args:
        model_or_wrapper: ``VLMWrapperBase``, ``ModelInternals``, or ``nn.Module``.
        layers: 0-based layer indices (default: all layers).
        components: Subset of ``("residual", "attn", "mlp")`` (alias ``"hidden_state"``).
        positions: Token position selector (default ``"last"``).
        schedule: ``"prefill"`` (default), ``"all"``, or ``"decode"``.
        to_cpu: Move captured tensors to CPU (default ``True``).
        dtype: Cast captured tensors to this dtype (default ``torch.float32``).

    Yields:
        ``dict[(layer_idx, component), Tensor]`` populated as hooked modules run.
    """
    _validate_site_schedule("output", schedule)
    internals = get_internals(model_or_wrapper)
    target_layers = list(range(internals.num_layers)) if layers is None else [int(i) for i in layers]
    comp_list = list(components)
    for comp in comp_list:
        _canonical_component(comp)

    store: dict[tuple[int, str], torch.Tensor] = {}
    call_counts: dict[tuple[int, str], int] = {}
    handles: list[Any] = []

    try:
        for layer_idx in target_layers:
            for comp in comp_list:
                key = (layer_idx, comp)
                call_counts[key] = 0
                mod = _module_for_component(internals, layer_idx, comp)

                def _make_capture(k: tuple[int, str]):
                    def _hook(_mod: Any, _inputs: tuple[Any, ...], output: Any):
                        c_idx = call_counts[k]
                        call_counts[k] = c_idx + 1
                        if not _should_fire(schedule, c_idx):
                            return output
                        hidden = _extract_hidden(output)
                        if hidden is None:
                            return output
                        sliced = _slice_positions(hidden, positions).detach()
                        if dtype is not None:
                            sliced = sliced.to(dtype=dtype)
                        if to_cpu:
                            sliced = sliced.cpu()
                        store[k] = sliced.clone()
                        return output

                    return _hook

                handles.append(mod.register_forward_hook(_make_capture(key)))

        yield store
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def patch_activations(
    model_or_wrapper: Any,
    activations: Mapping[tuple[int, str], torch.Tensor],
    *,
    positions: PositionSpec = "last",
    schedule: str = "prefill",
) -> Iterator[None]:
    """Patch one or more ``(layer, component)`` activations during forward execution.

    Args:
        model_or_wrapper: ``VLMWrapperBase``, ``ModelInternals``, or ``nn.Module``.
        activations: Mapping ``{(layer_idx, component): cached_tensor}``.
        positions: Token position selector matching how ``activations`` were captured.
        schedule: ``"prefill"`` (default), ``"all"``, or ``"decode"``.
    """
    _validate_site_schedule("output", schedule)
    internals = get_internals(model_or_wrapper)
    handles: list[Any] = []
    call_counts: dict[tuple[int, str], int] = {}

    try:
        for (layer_idx, comp), cached in activations.items():
            key = (int(layer_idx), comp)
            call_counts[key] = 0
            mod = _module_for_component(internals, int(layer_idx), comp)

            def _make_patch(k: tuple[int, str], replacement: torch.Tensor):
                def _hook(_mod: Any, _inputs: tuple[Any, ...], output: Any):
                    c_idx = call_counts[k]
                    call_counts[k] = c_idx + 1
                    if not _should_fire(schedule, c_idx):
                        return output
                    hidden = _extract_hidden(output)
                    if hidden is None:
                        return output
                    rep = replacement
                    # Broadcast a 1D (D,) vector across batch when patching a single position.
                    if (
                        rep.dim() == 1
                        and hidden.dim() == 3
                        and (positions == "last" or isinstance(positions, int))
                    ):
                        rep = rep.unsqueeze(0).expand(hidden.shape[0], -1)
                    new_hidden = _write_positions(hidden, positions, rep)
                    return _replace_hidden(output, new_hidden)

                return _hook

            handles.append(mod.register_forward_hook(_make_patch(key, cached)))

        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def forward_with_logits(
    model_or_wrapper: Any,
    *,
    image: Image.Image | None = None,
    text: str | None = None,
    inputs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, int]:
    """Run a single forward pass and return ``(last_token_logits, seq_len)``.

    Supports:
      - ``VLMWrapperBase`` with ``image`` + ``text`` (VL pass), ``text`` only (TT pass),
        or explicit ``inputs`` dict.
      - Raw ``torch.nn.Module`` with explicit ``inputs`` dict.

    Returns:
        ``(last_token_logits, seq_len)`` where ``last_token_logits`` has shape
        ``(vocab_size,)`` on the model's device.
    """
    if isinstance(model_or_wrapper, VLMWrapperBase):
        if inputs is not None:
            outputs = model_or_wrapper.run_forward(
                inputs,
                output_hidden_states=False,
                output_attentions=False,
                use_cache=False,
            )
        elif image is not None:
            if text is None:
                raise ValueError("text must be provided when image is specified.")
            with model_or_wrapper.prepared_vl(image, text) as fwd_inputs:
                outputs = model_or_wrapper.run_forward(
                    fwd_inputs,
                    output_hidden_states=False,
                    output_attentions=False,
                    use_cache=False,
                )
        elif text is not None:
            fwd_inputs = model_or_wrapper.prepare_text(text)
            outputs = model_or_wrapper.run_forward(
                fwd_inputs,
                output_hidden_states=False,
                output_attentions=False,
                use_cache=False,
            )
        else:
            raise ValueError("Provide either (image, text), text, or inputs.")
    else:
        if inputs is None:
            raise ValueError("Raw nn.Module requires an explicit inputs dict.")
        outputs = model_or_wrapper(
            **inputs,
            output_hidden_states=False,
            output_attentions=False,
            use_cache=False,
        )

    if not hasattr(outputs, "logits") or outputs.logits is None:
        raise RuntimeError(
            f"Forward pass for {type(model_or_wrapper).__name__} did not return .logits."
        )
    logits = outputs.logits  # (B, T, V)
    return logits[0, -1, :].detach(), int(logits.shape[1])


def _get_tokenizer(tokenizer_or_wrapper: Any) -> Any:
    if isinstance(tokenizer_or_wrapper, VLMWrapperBase):
        tok = tokenizer_or_wrapper.tokenizer
        if tok is None:
            raise AttributeError(
                f"Wrapper {type(tokenizer_or_wrapper).__name__} has no loaded tokenizer."
            )
        return tok
    if hasattr(tokenizer_or_wrapper, "tokenizer") and tokenizer_or_wrapper.tokenizer is not None:
        return tokenizer_or_wrapper.tokenizer
    return tokenizer_or_wrapper


def resolve_token_ids(
    tokenizer_or_wrapper: Any,
    tokens: Sequence[str],
    *,
    first_piece_only: bool = True,
) -> list[int]:
    """Resolve target strings to a sorted, deduplicated list of vocabulary token IDs.

    Args:
        tokenizer_or_wrapper: Tokenizer, processor, or ``VLMWrapperBase``.
        tokens: Target strings (e.g. ``["Yes", "yes"]`` or ``["No", "no"]``).
        first_piece_only: If ``True`` (default), keep only the first subword piece
            of each string (matching next-token logit scoring).
    """
    tok = _get_tokenizer(tokenizer_or_wrapper)
    ids: set[int] = set()
    for text in tokens:
        encoded = tok(text, add_special_tokens=False)
        pieces = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        if not pieces:
            continue
        if isinstance(pieces[0], list):
            pieces = pieces[0]
        if not pieces:
            continue
        if first_piece_only:
            ids.add(int(pieces[0]))
        else:
            ids.update(int(p) for p in pieces)
    return sorted(ids)


def token_probs(logits: torch.Tensor, token_ids: Sequence[int]) -> float:
    """Compute summed softmax probability over ``token_ids`` from 1D ``logits``."""
    if not token_ids:
        return 0.0
    probs = torch.softmax(logits.float(), dim=-1)
    idx = torch.as_tensor(list(token_ids), dtype=torch.long, device=probs.device)
    return float(probs.index_select(-1, idx).sum().item())


def recovery_rate(
    p_patched: float,
    p_baseline: float,
    p_target: float,
    *,
    eps: float = 1e-8,
) -> float:
    """Compute normalized causal recovery rate ``(p_patched - p_baseline) / (p_target - p_baseline)``.

    Returns ``float('nan')`` when ``|p_target - p_baseline| < eps``.
    """
    denom = p_target - p_baseline
    if abs(denom) < eps:
        return float("nan")
    return float((p_patched - p_baseline) / denom)
