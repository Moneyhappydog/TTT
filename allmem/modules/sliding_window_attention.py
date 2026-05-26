"""Version-light sliding-window attention wrapper with attention sinks."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.masks import build_swa_sink_mask


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q/k tensors shaped ``[B, heads, T, Dh]``.

    ``cos`` and ``sin`` may be ``[T, Dh]`` or ``[B, T, Dh]``.
    """

    if cos.dim() == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if cos.dim() != 3:
        raise ValueError(f"expected cos/sin shape [T,D] or [B,T,D], got {tuple(cos.shape)}")
    cos = cos.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    sin = sin.unsqueeze(1).to(dtype=q.dtype, device=q.device)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads for grouped-query attention."""

    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class SlidingWindowAttentionWithSinks(nn.Module):
    """Wrap a Qwen-like attention module and replace its mask with SWA+sinks.

    This Step-3 version supports full/prefill forward only. Incremental cache is
    intentionally deferred to a later step.
    """

    def __init__(self, attention: nn.Module, hf_config: Any, allmem_config: AllMemConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.attention = attention
        self.layer_idx = layer_idx
        self.hidden_size = int(getattr(hf_config, "hidden_size"))
        self.num_heads = int(getattr(hf_config, "num_attention_heads"))
        self.num_key_value_heads = int(getattr(hf_config, "num_key_value_heads", self.num_heads))
        self.head_dim = int(getattr(hf_config, "head_dim", self.hidden_size // self.num_heads))
        if self.num_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError("num_attention_heads * head_dim must equal hidden_size")

        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.window_size = allmem_config.window_size
        self.num_sinks = allmem_config.num_sinks
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.num_sinks < 0:
            raise ValueError("num_sinks must be >= 0")

        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj
        self.o_proj = attention.o_proj

    @classmethod
    def from_dims(
        cls,
        attention: nn.Module,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        allmem_config: AllMemConfig,
        layer_idx: int = 0,
    ) -> "SlidingWindowAttentionWithSinks":
        hf_config = SimpleNamespace(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=hidden_size // num_attention_heads,
        )
        return cls(attention, hf_config, allmem_config, layer_idx=layer_idx)

    def _shape_q(self, tensor: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        return tensor.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def _shape_kv(self, tensor: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        return tensor.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    def _combined_mask(
        self,
        batch_size: int,
        seq_len: int,
        attention_mask: Optional[torch.Tensor],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        bool_mask = build_swa_sink_mask(seq_len, self.num_sinks, self.window_size, device=device)
        bool_mask = bool_mask.view(1, 1, seq_len, seq_len).expand(batch_size, 1, seq_len, seq_len)
        additive = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device)
        additive = additive.masked_fill(bool_mask, torch.finfo(dtype).min)

        if attention_mask is None:
            return additive

        if attention_mask.dtype == torch.bool:
            if attention_mask.dim() == 2:
                key_mask = ~attention_mask[:, None, None, :]
                return additive.masked_fill(key_mask, torch.finfo(dtype).min)
            if attention_mask.dim() == 4:
                return additive.masked_fill(attention_mask, torch.finfo(dtype).min)
            raise ValueError(f"unsupported bool attention_mask shape: {tuple(attention_mask.shape)}")

        mask = attention_mask.to(dtype=dtype, device=device)
        if mask.dim() == 2:
            key_mask = (mask == 0)[:, None, None, :]
            return additive.masked_fill(key_mask, torch.finfo(dtype).min)
        if mask.dim() == 4:
            return additive + mask
        raise ValueError(f"unsupported attention_mask shape: {tuple(attention_mask.shape)}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Any] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        if past_key_value is not None or use_cache:
            raise NotImplementedError("SWA cache support is deferred to a later step")
        del position_ids, cache_position, kwargs

        batch_size, seq_len, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"expected hidden_size={self.hidden_size}, got {hidden_size}")

        query_states = self._shape_q(self.q_proj(hidden_states), batch_size, seq_len)
        key_states = self._shape_kv(self.k_proj(hidden_states), batch_size, seq_len)
        value_states = self._shape_kv(self.v_proj(hidden_states), batch_size, seq_len)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        additive_mask = self._combined_mask(
            batch_size,
            seq_len,
            attention_mask,
            dtype=attn_weights.dtype,
            device=attn_weights.device,
        )
        attn_weights = attn_weights + additive_mask
        attn_probs = F.softmax(attn_weights.float(), dim=-1).to(dtype=query_states.dtype)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_probs if output_attentions else None, None
