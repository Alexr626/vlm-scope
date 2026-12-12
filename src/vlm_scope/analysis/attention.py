"""Cross-modal attention extraction and visual-head ranking utilities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def extract_cross_modal_attention(
    attentions: Sequence[torch.Tensor],
    text_positions: Sequence[int],
    img_start: int,
    img_end: int,
    *,
    agg: str = "max",
) -> dict[tuple[int, int], np.ndarray]:
    """Compute cross-modal attention from text query tokens to each visual token.

    For each ``(layer, head)`` pair, aggregates ``A^{l,h}[t, j]`` over ``t in text_positions``
    for each image token ``j in [img_start, img_end)``.

    Args:
        attentions: Sequence of attention tensors, one per layer, each of shape
            ``(B, num_heads, seq_len, seq_len)``.
        text_positions: Token indices of text query tokens.
        img_start: First image token index (inclusive).
        img_end: Last image token index (exclusive).
        agg: Aggregation across text query tokens: ``"max"`` (default), ``"mean"``, or ``"sum"``.

    Returns:
        ``dict[(layer, head), np.ndarray]`` with values of shape ``(num_image_tokens,)``.
    """
    if agg not in ("max", "mean", "sum"):
        raise ValueError(f"agg must be 'max', 'mean', or 'sum', got {agg!r}")

    result: dict[tuple[int, int], np.ndarray] = {}
    text_pos = np.asarray(text_positions, dtype=np.int64)

    for layer_idx, attn_l in enumerate(attentions):
        attn_np = attn_l[0].detach().cpu().float().numpy()  # (H, T, T)
        num_heads, seq_len, _ = attn_np.shape

        valid_text = text_pos[(text_pos >= 0) & (text_pos < seq_len)]
        img_s = max(0, min(img_start, seq_len))
        img_e = max(0, min(img_end, seq_len))
        if img_s >= img_e or len(valid_text) == 0:
            continue

        img_cols = np.arange(img_s, img_e)
        for head_idx in range(num_heads):
            text_to_img = attn_np[head_idx][np.ix_(valid_text, img_cols)]
            if agg == "max":
                reduced = text_to_img.max(axis=0)
            elif agg == "mean":
                reduced = text_to_img.mean(axis=0)
            else:
                reduced = text_to_img.sum(axis=0)
            result[(layer_idx, head_idx)] = reduced

    return result


def rank_heads_by_visual_attention(
    cross_modal_dict: dict[tuple[int, int], np.ndarray],
    top_n: int = 3,
    *,
    return_scores: bool = False,
) -> list[tuple[int, int]] | list[tuple[tuple[int, int], float]]:
    """Rank ``(layer, head)`` pairs by summed attention mass over visual tokens."""
    scores = {key: float(np.sum(arr)) for key, arr in cross_modal_dict.items()}
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:top_n]
    if return_scores:
        return [(key, scores[key]) for key in ranked]
    return ranked


def effective_visual_attention(
    cross_modal_dict: dict[tuple[int, int], np.ndarray],
    top_heads: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Average cross-modal visual attention maps across ``top_heads``."""
    arrays = [cross_modal_dict[h] for h in top_heads if h in cross_modal_dict]
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    return np.mean(arrays, axis=0)
