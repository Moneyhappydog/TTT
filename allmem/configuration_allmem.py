"""Configuration helpers for the ALLMEM reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class AllMemConfig:
    """Small config object for ALLMEM-specific hyperparameters.

    The HuggingFace model config remains the source of truth for base-model
    dimensions such as hidden size and attention head counts.
    """

    base_model_name_or_path: str = "Qwen/Qwen3-0.6B"
    window_size: int = 2048
    num_sinks: int = 128
    chunk_size: int = 2048
    mem_dim: int = 512
    n_mem_heads: Optional[int] = None
    memory_ffn_dim: Optional[int] = None
    conv_kernel_size: int = 3
    use_conv1d: bool = True
    alpha_init: float = 0.0
    inner_create_graph: bool = True
    detach_inner_update: bool = False
    freeze_swa: bool = True
    freeze_mlp: bool = True
    freeze_base_norms: bool = True
    rms_norm_eps: float = 1e-6

    def validate(self, *, num_key_value_heads: Optional[int] = None) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.num_sinks < 0:
            raise ValueError("num_sinks must be >= 0")
        if self.mem_dim < 1:
            raise ValueError("mem_dim must be >= 1")
        if self.conv_kernel_size < 1:
            raise ValueError("conv_kernel_size must be >= 1")

        n_mem_heads = self.resolve_n_mem_heads(num_key_value_heads)
        if self.mem_dim % n_mem_heads != 0:
            raise ValueError(
                f"mem_dim ({self.mem_dim}) must be divisible by n_mem_heads ({n_mem_heads})"
            )

    def resolve_n_mem_heads(self, num_key_value_heads: Optional[int] = None) -> int:
        n_mem_heads = self.n_mem_heads if self.n_mem_heads is not None else num_key_value_heads
        if n_mem_heads is None:
            raise ValueError("n_mem_heads or num_key_value_heads must be provided")
        if n_mem_heads < 1:
            raise ValueError("n_mem_heads must be >= 1")
        return n_mem_heads

    def memory_head_dim(self, *, num_key_value_heads: Optional[int] = None) -> int:
        self.validate(num_key_value_heads=num_key_value_heads)
        return self.mem_dim // self.resolve_n_mem_heads(num_key_value_heads)

    def memory_ffn_hidden_dim(self, *, num_key_value_heads: Optional[int] = None) -> int:
        if self.memory_ffn_dim is not None:
            if self.memory_ffn_dim < 1:
                raise ValueError("memory_ffn_dim must be >= 1")
            return self.memory_ffn_dim
        return 4 * self.memory_head_dim(num_key_value_heads=num_key_value_heads)
