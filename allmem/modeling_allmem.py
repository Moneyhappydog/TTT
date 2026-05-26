"""Decoder-layer composition for ALLMEM."""

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.memory_layer import AllMemMemoryLayer
from allmem.modules.rmsnorm import RMSNorm
from allmem.modules.sliding_window_attention import SlidingWindowAttentionWithSinks


class AllMemDecoderLayer(nn.Module):
    """Wrap a Qwen-like decoder layer with SWA+sinks and ALLMEM memory."""

    def __init__(self, qwen_layer: nn.Module, hf_config: Any, allmem_config: AllMemConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(hf_config.hidden_size)
        eps = float(getattr(hf_config, "rms_norm_eps", allmem_config.rms_norm_eps))

        self.input_layernorm_swa = qwen_layer.input_layernorm
        self.self_attn_swa = SlidingWindowAttentionWithSinks(
            qwen_layer.self_attn,
            hf_config,
            allmem_config,
            layer_idx=layer_idx,
        )
        self.input_layernorm_mem = RMSNorm(self.hidden_size, eps=eps)
        self.memory = AllMemMemoryLayer(hf_config, allmem_config, layer_idx=layer_idx)
        self.alpha = nn.Parameter(torch.full((self.hidden_size,), float(allmem_config.alpha_init)))

        self.post_attention_layernorm = qwen_layer.post_attention_layernorm
        self.mlp = qwen_layer.mlp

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
    ) -> tuple:
        residual = hidden_states
        swa_input = self.input_layernorm_swa(hidden_states)
        mem_input = self.input_layernorm_mem(hidden_states)

        swa_out, attn_weights, present_key_value = self.self_attn_swa(
            swa_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        mem_out = self.memory(mem_input)
        token_mixer_out = swa_out + self.alpha.view(1, 1, -1) * mem_out
        hidden_states = residual + token_mixer_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs
