"""Mask utilities for sliding-window attention with attention sinks."""

from __future__ import annotations

import torch


def build_swa_sink_mask(
    seq_len: int,
    num_sinks: int,
    window_size: int,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a bool mask for SWA with sinks.

    Shape is ``[seq_len, seq_len]``. ``True`` means masked/invisible and
    ``False`` means visible.
    """

    if seq_len < 0:
        raise ValueError("seq_len must be >= 0")
    if num_sinks < 0:
        raise ValueError("num_sinks must be >= 0")
    if window_size < 1:
        raise ValueError("window_size must be >= 1")

    positions = torch.arange(seq_len, device=device)
    query_pos = positions[:, None]
    key_pos = positions[None, :]

    causal = key_pos <= query_pos
    effective_sinks = min(num_sinks, seq_len)
    is_sink = key_pos < effective_sinks
    in_window = key_pos >= (query_pos - window_size + 1)
    visible = causal & (is_sink | in_window)
    return ~visible


def build_swa_sink_additive_mask(
    seq_len: int,
    num_sinks: int,
    window_size: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return an additive attention mask with 0 for visible and min for masked."""

    bool_mask = build_swa_sink_mask(seq_len, num_sinks, window_size, device=device)
    additive_mask = torch.zeros((seq_len, seq_len), dtype=dtype, device=device)
    return additive_mask.masked_fill(bool_mask, torch.finfo(dtype).min)
