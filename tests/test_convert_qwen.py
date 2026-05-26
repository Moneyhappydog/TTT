from types import SimpleNamespace

import pytest
import torch
from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.convert_qwen_to_allmem import (
    convert_qwen_to_allmem,
    freeze_for_allmem,
    get_decoder_layers,
    iter_trainable_parameter_names,
    parameter_count_summary,
)
from allmem.modeling_allmem import AllMemDecoderLayer


class FakeQwenAttention(nn.Module):
    def __init__(self, hidden_size=16, num_heads=4, num_kv_heads=2):
        super().__init__()
        head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class FakeMLP(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_size, 32), nn.SiLU(), nn.Linear(32, hidden_size))

    def forward(self, x):
        return self.net(x)


class FakeDecoderLayer(nn.Module):
    def __init__(self, hidden_size=16, num_heads=4, num_kv_heads=2):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = FakeQwenAttention(hidden_size, num_heads, num_kv_heads)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = FakeMLP(hidden_size)


class FakeBackbone(nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList([FakeDecoderLayer() for _ in range(num_layers)])


class FakeCausalLM(nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
        )
        self.model = FakeBackbone(num_layers)


def make_allmem_config():
    return AllMemConfig(
        window_size=3,
        num_sinks=1,
        chunk_size=2,
        mem_dim=8,
        n_mem_heads=2,
        memory_ffn_dim=4,
        use_conv1d=False,
    )


def test_convert_replaces_decoder_layers_in_place():
    model = FakeCausalLM(num_layers=3)
    converted = convert_qwen_to_allmem(model, make_allmem_config())
    assert converted is model
    assert all(isinstance(layer, AllMemDecoderLayer) for layer in model.model.layers)
    assert model.config.allmem.mem_dim == 8


def test_allmem_decoder_forward_backward_tuple_contract():
    model = convert_qwen_to_allmem(FakeCausalLM(num_layers=1), make_allmem_config())
    layer = model.model.layers[0]
    x = torch.randn(2, 5, 16, requires_grad=True)
    outputs = layer(x, output_attentions=True)
    assert len(outputs) == 2
    hidden_states, attn_weights = outputs
    assert hidden_states.shape == x.shape
    assert attn_weights.shape == (2, 4, 5, 5)
    hidden_states.square().mean().backward()
    assert x.grad is not None
    assert layer.alpha.grad is not None
    assert layer.memory.out_proj.weight.grad is not None


def test_alpha_initializes_to_zero():
    model = convert_qwen_to_allmem(FakeCausalLM(num_layers=1), make_allmem_config())
    layer = model.model.layers[0]
    assert torch.count_nonzero(layer.alpha).item() == 0


def test_freeze_for_allmem_only_leaves_expected_parameters_trainable():
    model = convert_qwen_to_allmem(FakeCausalLM(num_layers=1), make_allmem_config())
    freeze_for_allmem(model)
    trainable_names = list(iter_trainable_parameter_names(model))
    assert trainable_names
    assert all(("memory" in name or "input_layernorm_mem" in name or "alpha" in name) for name in trainable_names)
    assert any("self_attn_swa" in name and "q_proj" in name for name, param in model.named_parameters() if not param.requires_grad)
    summary = parameter_count_summary(model)
    assert summary["trainable"] > 0
    assert summary["frozen"] > 0
    assert summary["total"] == summary["trainable"] + summary["frozen"]


def test_get_decoder_layers_rejects_non_hf_shape():
    with pytest.raises(ValueError):
        get_decoder_layers(nn.Linear(2, 2))


def test_allmem_decoder_no_grad_forward_still_runs_memory_inner_update():
    model = convert_qwen_to_allmem(FakeCausalLM(num_layers=1), make_allmem_config())
    layer = model.model.layers[0]
    layer.eval()
    with torch.no_grad():
        outputs = layer(torch.randn(1, 4, 16))
    assert outputs[0].shape == (1, 4, 16)
