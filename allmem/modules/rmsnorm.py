"""RMSNorm variants used by ALLMEM modules."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last dimension."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be >= 1")
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(variance + self.eps)
        return (normalized.to(dtype=input_dtype) * self.weight).to(dtype=input_dtype)


class HeadwiseRMSNorm(nn.Module):
    """RMSNorm applied independently to ``[num_heads, head_dim]`` channels."""

    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        if head_dim < 1:
            raise ValueError("head_dim must be >= 1")
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        original_shape = x.shape

        if x.shape[-2:] == (self.num_heads, self.head_dim):
            x_heads = x
            restore_flat = False
        elif x.shape[-1] == self.num_heads * self.head_dim:
            x_heads = x.view(*x.shape[:-1], self.num_heads, self.head_dim)
            restore_flat = True
        else:
            raise ValueError(
                "expected trailing shape [num_heads, head_dim] or flattened "
                f"{self.num_heads * self.head_dim}, got {tuple(original_shape)}"
            )

        x_float = x_heads.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(variance + self.eps)
        out = (normalized.to(dtype=input_dtype) * self.weight).to(dtype=input_dtype)
        if restore_flat:
            return out.reshape(*original_shape)
        return out
