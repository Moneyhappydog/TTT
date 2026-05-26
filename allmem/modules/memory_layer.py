"""Standalone nonlinear TTT memory layer for the ALLMEM reproduction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.rmsnorm import HeadwiseRMSNorm, RMSNorm


class CausalDepthwiseConv1d(nn.Module):
    """Depthwise causal Conv1d over sequence positions."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be >= 1")
        if kernel_size < 1:
            raise ValueError("kernel_size must be >= 1")
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        x_t = x.transpose(1, 2)
        x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        return self.conv(x_t).transpose(1, 2)


class AllMemMemoryLayer(nn.Module):
    """ALLMEM memory branch.

    This is the Step-2 standalone implementation. It preserves a differentiable
    inner update by default. Setting ``detach_inner_update=True`` is useful only
    for debugging memory use; it blocks meta-gradients through the fast-weight
    update and should not be used for faithful training.
    """

    def __init__(self, hf_config: Any, allmem_config: AllMemConfig, layer_idx: int = 0) -> None:
        super().__init__()
        hidden_size = int(hf_config.hidden_size)
        num_kv_heads = int(getattr(hf_config, "num_key_value_heads", hf_config.num_attention_heads))
        allmem_config.validate(num_key_value_heads=num_kv_heads)

        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.mem_dim = allmem_config.mem_dim
        self.n_heads = allmem_config.resolve_n_mem_heads(num_kv_heads)
        self.head_dim = allmem_config.memory_head_dim(num_key_value_heads=num_kv_heads)
        self.memory_ffn_dim = allmem_config.memory_ffn_hidden_dim(num_key_value_heads=num_kv_heads)
        self.chunk_size = allmem_config.chunk_size
        self.inner_create_graph = allmem_config.inner_create_graph
        self.detach_inner_update = allmem_config.detach_inner_update
        self.use_conv1d = allmem_config.use_conv1d
        self.eps = allmem_config.rms_norm_eps

        self.q_proj = nn.Linear(hidden_size, self.mem_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.mem_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.mem_dim, bias=False)
        self.lr_proj = nn.Linear(hidden_size, self.n_heads, bias=True)
        self.mu_proj = nn.Linear(hidden_size, self.n_heads, bias=True)
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(self.mem_dim, hidden_size, bias=False)

        if self.use_conv1d:
            self.q_conv = CausalDepthwiseConv1d(self.mem_dim, allmem_config.conv_kernel_size)
            self.k_conv = CausalDepthwiseConv1d(self.mem_dim, allmem_config.conv_kernel_size)
            self.v_conv = CausalDepthwiseConv1d(self.mem_dim, allmem_config.conv_kernel_size)
        else:
            self.q_conv = nn.Identity()
            self.k_conv = nn.Identity()
            self.v_conv = nn.Identity()

        self.q_norm = RMSNorm(self.mem_dim, eps=self.eps)
        self.k_norm = RMSNorm(self.mem_dim, eps=self.eps)
        self.out_norm = HeadwiseRMSNorm(self.n_heads, self.head_dim, eps=self.eps)

        scale = self.head_dim**-0.5
        self.init_W_gate = nn.Parameter(torch.randn(self.n_heads, self.memory_ffn_dim, self.head_dim) * scale)
        self.init_W_up = nn.Parameter(torch.randn(self.n_heads, self.memory_ffn_dim, self.head_dim) * scale)
        self.init_W_down = nn.Parameter(torch.randn(self.n_heads, self.head_dim, self.memory_ffn_dim) * scale)

    @classmethod
    def from_dims(
        cls,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        allmem_config: AllMemConfig,
        layer_idx: int = 0,
    ) -> "AllMemMemoryLayer":
        hf_config = SimpleNamespace(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
        )
        return cls(hf_config, allmem_config, layer_idx=layer_idx)

    def retrieve(
        self,
        q: torch.Tensor,
        W_gate: torch.Tensor,
        W_up: torch.Tensor,
        W_down: torch.Tensor,
    ) -> torch.Tensor:
        """Retrieve values from nonlinear fast weights.

        q: [B, C, N, Dh]
        W_gate/W_up: [B, N, F, Dh]
        W_down: [B, N, Dh, F]
        returns: [B, C, N, Dh]
        """

        h_gate = torch.einsum("bcnd,bnfd->bcnf", q, W_gate)
        h_in = torch.einsum("bcnd,bnfd->bcnf", q, W_up)
        activations = F.silu(h_gate) * h_in
        return torch.einsum("bcnf,bndf->bcnd", activations, W_down) + q

    def normalize_fast_weights(
        self,
        W_gate: torch.Tensor,
        W_up: torch.Tensor,
        W_down: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            F.normalize(W_gate, p=2, dim=-1, eps=self.eps),
            F.normalize(W_up, p=2, dim=-1, eps=self.eps),
            F.normalize(W_down, p=2, dim=-1, eps=self.eps),
        )

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        q = self.q_conv(self.q_proj(x))
        k = self.k_conv(self.k_proj(x))
        v = self.v_conv(self.v_proj(x))

        q = self.q_norm(q).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_norm(k).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim)
        q = F.normalize(q, p=2, dim=-1, eps=self.eps)
        k = F.normalize(k, p=2, dim=-1, eps=self.eps)
        return q, k, v

    def _initial_fast_weights(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W_gate = self.init_W_gate.unsqueeze(0).expand(batch_size, -1, -1, -1)
        W_up = self.init_W_up.unsqueeze(0).expand(batch_size, -1, -1, -1)
        W_down = self.init_W_down.unsqueeze(0).expand(batch_size, -1, -1, -1)
        return W_gate, W_up, W_down, torch.zeros_like(W_gate), torch.zeros_like(W_up), torch.zeros_like(W_down)

    def forward(self, x: torch.Tensor, *, return_debug: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict]:
        outer_grad_enabled = torch.is_grad_enabled()
        batch_size, seq_len, hidden_size = x.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"expected hidden_size={self.hidden_size}, got {hidden_size}")

        q, k, v = self._project_qkv(x)
        eta_all = F.softplus(self.lr_proj(x))
        mu_all = torch.sigmoid(self.mu_proj(x))

        W_gate, W_up, W_down, M_gate, M_up, M_down = self._initial_fast_weights(batch_size)
        outputs = []
        debug = {"chunk_ranges": [], "eta": [], "mu": []}

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            qj = q[:, start:end]
            kj = k[:, start:end]
            vj = v[:, start:end]

            outputs.append(self.retrieve(qj, W_gate, W_up, W_down))

            with torch.enable_grad():
                if self.detach_inner_update or not outer_grad_enabled:
                    W_for_grad = (
                        W_gate.detach().requires_grad_(True),
                        W_up.detach().requires_grad_(True),
                        W_down.detach().requires_grad_(True),
                    )
                else:
                    W_for_grad = (W_gate, W_up, W_down)

                Wg_norm, Wu_norm, Wd_norm = self.normalize_fast_weights(*W_for_grad)
                pred = self.retrieve(kj, Wg_norm, Wu_norm, Wd_norm)
                inner_loss = -(pred * vj).sum()
                gWg, gWu, gWd = torch.autograd.grad(
                    inner_loss,
                    W_for_grad,
                    create_graph=(
                        outer_grad_enabled
                        and self.training
                        and self.inner_create_graph
                        and not self.detach_inner_update
                    ),
                    retain_graph=outer_grad_enabled and self.training,
                )

            eta = eta_all[:, start:end].mean(dim=1).view(batch_size, self.n_heads, 1, 1)
            mu = mu_all[:, start:end].mean(dim=1).view(batch_size, self.n_heads, 1, 1)
            M_gate = mu * M_gate - eta * gWg
            M_up = mu * M_up - eta * gWu
            M_down = mu * M_down - eta * gWd
            W_gate = W_gate + M_gate
            W_up = W_up + M_up
            W_down = W_down + M_down

            if return_debug:
                debug["chunk_ranges"].append((start, end))
                debug["eta"].append(eta.detach())
                debug["mu"].append(mu.detach())

        y = torch.cat(outputs, dim=1).reshape(batch_size, seq_len, self.mem_dim)
        y = self.out_norm(y)
        y = self.out_proj(y)
        y = y * torch.sigmoid(self.gate_proj(x))
        if return_debug:
            return y, debug
        return y
