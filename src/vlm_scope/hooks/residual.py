"""Residual-stream capture and editing context managers.

Supports hooking three residual sites per transformer block:
  - ``"input"``  : pre-hook on ``layer(l)`` (residual stream entering block ``l``)
  - ``"normed"`` : forward hook on ``input_layernorm(l)`` (post-RMSNorm input to attention)
  - ``"output"`` : forward hook on ``layer(l)`` (residual stream leaving block ``l``)

All layer indices are 0-based (``0 .. num_layers - 1``). Per-layer ``call_idx``
counters track hook invocations inside the context manager so ``schedule``
cleanly distinguishes prefill (``call_idx == 0``) from autoregressive decode
steps (``call_idx >= 1``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from vlm_scope.models.internals import get_internals

_VALID_SITES = ("input", "normed", "output")
_VALID_SCHEDULES = ("all", "prefill", "decode")

PositionSpec = str | int | slice | Sequence[int]
EditFn = Callable[[torch.Tensor, int, int], torch.Tensor]


class ResidualStore(dict[int, torch.Tensor]):
    """``dict[int, Tensor]`` storing the latest captured activation per layer.

    Attributes:
        calls: ``dict[int, list[Tensor]]`` recording every captured call in order.
        call_counts: ``dict[int, int]`` recording total hook invocations per layer.
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: dict[int, list[torch.Tensor]] = {}
        self.call_counts: dict[int, int] = {}


def _extract_hidden(output: Any) -> torch.Tensor | None:
    """Extract the leading hidden-state tensor from a Tensor or tuple output."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _replace_hidden(output: Any, new_hidden: torch.Tensor) -> Any:
    """Rebuild a module output preserving tuple vs bare-Tensor structure."""
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    return new_hidden


def _validate_site_schedule(site: str, schedule: str) -> None:
    if site not in _VALID_SITES:
        raise ValueError(f"site must be one of {_VALID_SITES}, got {site!r}")
    if schedule not in _VALID_SCHEDULES:
        raise ValueError(f"schedule must be one of {_VALID_SCHEDULES}, got {schedule!r}")


def _should_fire(schedule: str, call_idx: int) -> bool:
    if schedule == "all":
        return True
    if schedule == "prefill":
        return call_idx == 0
    return call_idx >= 1  # decode


def _resolve_index_list(seq_len: int, indices: Sequence[int]) -> list[int]:
    resolved: list[int] = []
    for raw in indices:
        idx = int(raw)
        if idx < 0:
            idx += seq_len
        if idx < 0 or idx >= seq_len:
            raise IndexError(
                f"Position index {raw} out of bounds for sequence length {seq_len}."
            )
        resolved.append(idx)
    return resolved


def _slice_positions(hidden: torch.Tensor, positions: PositionSpec) -> torch.Tensor:
    """Select token positions along sequence dim 1 of ``hidden`` (shape ``(B, T, D)``)."""
    if hidden.dim() < 3:
        return hidden
    seq_len = int(hidden.shape[1])
    if positions == "last":
        return hidden[:, -1, :]
    if positions == "all":
        return hidden
    if isinstance(positions, int):
        idx = positions if positions >= 0 else seq_len + positions
        if idx < 0 or idx >= seq_len:
            raise IndexError(
                f"Position index {positions} out of bounds for sequence length {seq_len}."
            )
        return hidden[:, idx, :]
    if isinstance(positions, slice):
        return hidden[:, positions, :]
    if isinstance(positions, Sequence):
        idx_list = _resolve_index_list(seq_len, positions)
        return hidden[:, idx_list, :]
    raise TypeError(f"Unsupported positions specification: {positions!r}")


def _write_positions(
    hidden: torch.Tensor, positions: PositionSpec, edited: torch.Tensor
) -> torch.Tensor:
    """Return a cloned hidden tensor with ``edited`` written at ``positions``."""
    edited_cast = edited.to(device=hidden.device, dtype=hidden.dtype)
    if hidden.dim() < 3 or positions == "all":
        return edited_cast.clone()
    new_hidden = hidden.clone()
    seq_len = int(hidden.shape[1])
    if positions == "last":
        new_hidden[:, -1, :] = edited_cast
        return new_hidden
    if isinstance(positions, int):
        idx = positions if positions >= 0 else seq_len + positions
        if idx < 0 or idx >= seq_len:
            raise IndexError(
                f"Position index {positions} out of bounds for sequence length {seq_len}."
            )
        new_hidden[:, idx, :] = edited_cast
        return new_hidden
    if isinstance(positions, slice):
        new_hidden[:, positions, :] = edited_cast
        return new_hidden
    if isinstance(positions, Sequence):
        idx_list = _resolve_index_list(seq_len, positions)
        new_hidden[:, idx_list, :] = edited_cast
        return new_hidden
    raise TypeError(f"Unsupported positions specification: {positions!r}")


def _extract_pre_hook_hidden(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[torch.Tensor | None, str]:
    if len(args) > 0 and isinstance(args[0], torch.Tensor):
        return args[0], "args"
    hs = kwargs.get("hidden_states")
    if isinstance(hs, torch.Tensor):
        return hs, "kwargs"
    return None, "none"


@contextmanager
def capture_residual(
    model_or_wrapper: Any,
    layers: Sequence[int] | None = None,
    *,
    site: str = "output",
    schedule: str = "all",
    positions: PositionSpec = "last",
    to_cpu: bool = True,
    dtype: torch.dtype | None = torch.float32,
) -> Iterator[ResidualStore]:
    """Capture residual-stream activations during forward passes or generation.

    Args:
        model_or_wrapper: ``VLMWrapperBase``, ``ModelInternals``, or ``nn.Module``.
        layers: 0-based transformer layer indices (default: all layers).
        site: ``"input"``, ``"normed"``, or ``"output"``.
        schedule: ``"all"``, ``"prefill"`` (``call_idx == 0``), or ``"decode"`` (``call_idx >= 1``).
        positions: ``"last"``, ``"all"``, int index, slice, or sequence of int indices.
        to_cpu: Move captured tensors to CPU (default ``True``).
        dtype: Cast captured tensors to this dtype if provided (default ``torch.float32``).

    Yields:
        :class:`ResidualStore` mapping ``layer_idx -> latest Tensor``, with full
        per-call history in ``store.calls[layer_idx]`` and invocation counts in
        ``store.call_counts[layer_idx]``.
    """
    _validate_site_schedule(site, schedule)
    internals = get_internals(model_or_wrapper)
    target_layers = list(range(internals.num_layers)) if layers is None else [int(i) for i in layers]

    store = ResidualStore()
    for layer_idx in target_layers:
        store.calls[layer_idx] = []
        store.call_counts[layer_idx] = 0

    handles: list[Any] = []

    def _record(layer_idx: int, hidden: torch.Tensor | None) -> None:
        call_idx = store.call_counts[layer_idx]
        store.call_counts[layer_idx] = call_idx + 1
        if hidden is None or not _should_fire(schedule, call_idx):
            return
        sliced = _slice_positions(hidden, positions).detach()
        if dtype is not None:
            sliced = sliced.to(dtype=dtype)
        if to_cpu:
            sliced = sliced.cpu()
        captured = sliced.clone()
        store[layer_idx] = captured
        store.calls[layer_idx].append(captured)

    try:
        for layer_idx in target_layers:
            if site == "input":
                mod = internals.layer(layer_idx)

                def _make_pre(idx: int):
                    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                        hidden, _ = _extract_pre_hook_hidden(args, kwargs)
                        _record(idx, hidden)
                        return None

                    return _pre_hook

                handles.append(mod.register_forward_pre_hook(_make_pre(layer_idx), with_kwargs=True))
            else:
                mod = internals.input_layernorm(layer_idx) if site == "normed" else internals.layer(layer_idx)

                def _make_fwd(idx: int):
                    def _fwd_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any):
                        _record(idx, _extract_hidden(output))
                        return output

                    return _fwd_hook

                handles.append(mod.register_forward_hook(_make_fwd(layer_idx)))

        yield store
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def edit_residual(
    model_or_wrapper: Any,
    layers: Sequence[int],
    edit_fn: EditFn,
    *,
    site: str = "output",
    schedule: str = "all",
    positions: PositionSpec = "last",
) -> Iterator[dict[int, int]]:
    """Edit residual-stream activations in-flight across selected transformer layers.

    Args:
        model_or_wrapper: ``VLMWrapperBase``, ``ModelInternals``, or ``nn.Module``.
        layers: 0-based transformer layer indices to hook.
        edit_fn: Callable ``(hidden_slice, layer_idx, call_idx) -> new_hidden_slice``.
        site: ``"input"``, ``"normed"``, or ``"output"``.
        schedule: ``"all"``, ``"prefill"`` (``call_idx == 0``), or ``"decode"`` (``call_idx >= 1``).
        positions: ``"last"``, ``"all"``, int index, slice, or sequence of int indices.

    Yields:
        ``dict[int, int]`` mapping each hooked layer index to its observed ``call_idx`` count.
    """
    _validate_site_schedule(site, schedule)
    internals = get_internals(model_or_wrapper)
    target_layers = [int(i) for i in layers]
    call_counts: dict[int, int] = {idx: 0 for idx in target_layers}
    handles: list[Any] = []

    try:
        for layer_idx in target_layers:
            if site == "input":
                mod = internals.layer(layer_idx)

                def _make_pre(idx: int):
                    def _pre_hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                        call_idx = call_counts[idx]
                        call_counts[idx] = call_idx + 1
                        if not _should_fire(schedule, call_idx):
                            return None
                        hidden, source = _extract_pre_hook_hidden(args, kwargs)
                        if hidden is None:
                            return None
                        sliced = _slice_positions(hidden, positions)
                        edited = edit_fn(sliced, idx, call_idx)
                        new_hidden = _write_positions(hidden, positions, edited)
                        if source == "args":
                            return ((new_hidden,) + args[1:], kwargs)
                        new_kwargs = dict(kwargs)
                        new_kwargs["hidden_states"] = new_hidden
                        return (args, new_kwargs)

                    return _pre_hook

                handles.append(mod.register_forward_pre_hook(_make_pre(layer_idx), with_kwargs=True))
            else:
                mod = internals.input_layernorm(layer_idx) if site == "normed" else internals.layer(layer_idx)

                def _make_fwd(idx: int):
                    def _fwd_hook(_mod: Any, _inputs: tuple[Any, ...], output: Any):
                        call_idx = call_counts[idx]
                        call_counts[idx] = call_idx + 1
                        if not _should_fire(schedule, call_idx):
                            return output
                        hidden = _extract_hidden(output)
                        if hidden is None:
                            return output
                        sliced = _slice_positions(hidden, positions)
                        edited = edit_fn(sliced, idx, call_idx)
                        new_hidden = _write_positions(hidden, positions, edited)
                        return _replace_hidden(output, new_hidden)

                    return _fwd_hook

                handles.append(mod.register_forward_hook(_make_fwd(layer_idx)))

        yield call_counts
    finally:
        for handle in handles:
            handle.remove()
