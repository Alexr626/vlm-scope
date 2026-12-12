"""Attention-knockout context manager for blocking targeted (query -> key) edges.

Hooks ``internals.attn(l)`` via a ``with_kwargs=True`` forward pre-hook and
injects ``-inf`` (``torch.finfo(dtype).min``) into the additive 4D attention mask
for every ``(head, query_pos, key_pos)`` triple to be knocked out.

Works with both eager and SDPA attention implementations, handles missing
(``None``) attention masks by synthesizing a causal 4D mask first, and supports
head-selective knockouts by expanding singleton head dimensions when needed.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from vlm_scope.models.internals import get_internals

from .residual import (
    PositionSpec,
    _extract_pre_hook_hidden,
    _resolve_index_list,
    _should_fire,
    _validate_site_schedule,
)


def _find_attention_mask_arg_index(module: torch.nn.Module) -> int | None:
    """Return the positional parameter index of ``attention_mask`` in ``module.forward``."""
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return None
    for idx, name in enumerate(sig.parameters):
        if name == "attention_mask":
            return idx
    return None


def _resolve_positions_list(length: int, spec: PositionSpec) -> list[int]:
    if spec == "last":
        return [length - 1]
    if spec == "all":
        return list(range(length))
    if isinstance(spec, int):
        idx = spec if spec >= 0 else length + spec
        if idx < 0 or idx >= length:
            raise IndexError(f"Position {spec} out of bounds for length {length}.")
        return [idx]
    if isinstance(spec, slice):
        return list(range(*spec.indices(length)))
    if isinstance(spec, Sequence):
        return _resolve_index_list(length, spec)
    raise TypeError(f"Unsupported position specification: {spec!r}")


def _build_causal_4d_mask(
    batch_size: int,
    q_len: int,
    k_len: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Construct an additive 4D causal mask of shape ``(B, 1, Q, K)``."""
    neg_inf = torch.finfo(dtype).min
    mask = torch.zeros((q_len, k_len), dtype=dtype, device=device)
    if q_len > 1:
        upper = torch.triu(
            torch.ones((q_len, k_len), dtype=torch.bool, device=device),
            diagonal=k_len - q_len + 1,
        )
        mask.masked_fill_(upper, neg_inf)
    return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, q_len, k_len).clone()


def _normalize_to_4d_additive_mask(
    existing_mask: torch.Tensor | None,
    *,
    batch_size: int,
    q_len: int,
    k_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Convert ``None``, 2D padding mask, or 4D additive mask to a writable 4D float mask."""
    if existing_mask is None:
        return _build_causal_4d_mask(
            batch_size, q_len, k_len, dtype=dtype, device=device
        )

    if existing_mask.dim() == 4:
        if existing_mask.dtype == torch.bool:
            neg_inf = torch.finfo(dtype).min
            out = torch.zeros(existing_mask.shape, dtype=dtype, device=device)
            out.masked_fill_(~existing_mask.to(device=device), neg_inf)
            return out
        return existing_mask.to(device=device, dtype=dtype).clone()

    if existing_mask.dim() == 2:
        # Standard HF 2D key-padding mask (1 = keep, 0 = mask out).
        base = _build_causal_4d_mask(
            batch_size, q_len, existing_mask.shape[1], dtype=dtype, device=device
        )
        neg_inf = torch.finfo(dtype).min
        pad_masked = (existing_mask.to(device=device) == 0).unsqueeze(1).unsqueeze(2)
        base.masked_fill_(pad_masked, neg_inf)
        return base

    raise ValueError(
        f"Unsupported attention_mask rank {existing_mask.dim()} (shape {tuple(existing_mask.shape)})."
    )


def _infer_past_length(kwargs: dict[str, Any]) -> int:
    past = kwargs.get("past_key_value", kwargs.get("past_key_values"))
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        try:
            return int(past.get_seq_length())
        except Exception:
            return 0
    if isinstance(past, tuple) and len(past) > 0 and isinstance(past[0], torch.Tensor):
        return int(past[0].shape[-2])
    return 0


@contextmanager
def attention_knockout(
    model_or_wrapper: Any,
    layers: Sequence[int],
    *,
    query_positions: PositionSpec = "last",
    key_positions: PositionSpec,
    heads: Sequence[int] | None = None,
    schedule: str = "prefill",
) -> Iterator[None]:
    """Block attention from ``query_positions`` to ``key_positions`` at selected layers.

    Args:
        model_or_wrapper: ``VLMWrapperBase``, ``ModelInternals``, or ``nn.Module``.
        layers: 0-based transformer layer indices to knock out.
        query_positions: Query token positions (default ``"last"``).
        key_positions: Key token positions to block (e.g. ``range(img_start, img_end)``).
        heads: Optional subset of attention head indices. When ``None`` (default),
            blocks all heads at the selected layers.
        schedule: ``"prefill"`` (default), ``"all"``, or ``"decode"``.
    """
    _validate_site_schedule("output", schedule)
    internals = get_internals(model_or_wrapper)
    target_layers = [int(i) for i in layers]
    head_list = [int(h) for h in heads] if heads is not None else None
    num_heads = internals.num_heads if head_list is not None else None
    if head_list is not None and num_heads is not None:
        for h in head_list:
            if h < 0 or h >= num_heads:
                raise IndexError(f"Head index {h} out of range [0, {num_heads}).")

    call_counts: dict[int, int] = {idx: 0 for idx in target_layers}
    handles: list[Any] = []

    try:
        for layer_idx in target_layers:
            attn_mod = internals.attn(layer_idx)
            mask_arg_idx = _find_attention_mask_arg_index(attn_mod)

            def _make_pre_hook(idx: int, arg_idx: int | None):
                def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                    call_idx = call_counts[idx]
                    call_counts[idx] = call_idx + 1
                    if not _should_fire(schedule, call_idx):
                        return None

                    hidden, _ = _extract_pre_hook_hidden(args, kwargs)
                    if hidden is None or hidden.dim() < 3:
                        return None

                    batch_size, q_len = int(hidden.shape[0]), int(hidden.shape[1])
                    mask_from_args = arg_idx is not None and len(args) > arg_idx
                    if mask_from_args:
                        existing_mask = args[arg_idx]
                    else:
                        existing_mask = kwargs.get("attention_mask")

                    if isinstance(existing_mask, torch.Tensor):
                        k_len = int(existing_mask.shape[-1])
                    else:
                        k_len = q_len + _infer_past_length(kwargs)

                    float_dtype = hidden.dtype if hidden.is_floating_point() else torch.float32
                    mask = _normalize_to_4d_additive_mask(
                        existing_mask if isinstance(existing_mask, torch.Tensor) else None,
                        batch_size=batch_size,
                        q_len=q_len,
                        k_len=k_len,
                        dtype=float_dtype,
                        device=hidden.device,
                    )

                    q_indices = _resolve_positions_list(q_len, query_positions)
                    k_indices = _resolve_positions_list(k_len, key_positions)
                    if not q_indices or not k_indices:
                        return None

                    if head_list is not None and num_heads is not None and mask.shape[1] == 1:
                        mask = mask.expand(batch_size, num_heads, q_len, k_len).clone()

                    neg_inf = torch.finfo(mask.dtype).min
                    q_t = torch.tensor(q_indices, dtype=torch.long, device=mask.device)
                    k_t = torch.tensor(k_indices, dtype=torch.long, device=mask.device)
                    q_grid, k_grid = torch.meshgrid(q_t, k_t, indexing="ij")

                    if head_list is None:
                        mask[:, :, q_grid, k_grid] = neg_inf
                    else:
                        for h in head_list:
                            mask[:, h, q_grid, k_grid] = neg_inf

                    if mask_from_args and arg_idx is not None:
                        args_list = list(args)
                        args_list[arg_idx] = mask
                        return (tuple(args_list), kwargs)

                    new_kwargs = dict(kwargs)
                    new_kwargs["attention_mask"] = mask
                    return (args, new_kwargs)

                return _pre_hook

            handles.append(
                attn_mod.register_forward_pre_hook(
                    _make_pre_hook(layer_idx, mask_arg_idx), with_kwargs=True
                )
            )

        yield
    finally:
        for handle in handles:
            handle.remove()
