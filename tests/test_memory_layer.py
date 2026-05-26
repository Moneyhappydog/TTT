import pytest
import torch

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.memory_layer import AllMemMemoryLayer


def make_layer(**overrides):
    cfg_kwargs = {
        "chunk_size": 3,
        "mem_dim": 16,
        "n_mem_heads": 4,
        "memory_ffn_dim": 8,
        "use_conv1d": False,
        "inner_create_graph": True,
        "detach_inner_update": False,
    }
    cfg_kwargs.update(overrides)
    cfg = AllMemConfig(**cfg_kwargs)
    return AllMemMemoryLayer.from_dims(
        hidden_size=24,
        num_attention_heads=6,
        num_key_value_heads=4,
        allmem_config=cfg,
    )


def test_memory_layer_output_shape_with_ragged_last_chunk():
    layer = make_layer(chunk_size=4)
    x = torch.randn(2, 10, 24)
    y, debug = layer(x, return_debug=True)
    assert y.shape == x.shape
    assert debug["chunk_ranges"] == [(0, 4), (4, 8), (8, 10)]


def test_memory_layer_backward_reaches_meta_parameters():
    layer = make_layer(chunk_size=3)
    layer.train()
    x = torch.randn(2, 7, 24, requires_grad=True)
    y = layer(x)
    loss = y.square().mean()
    loss.backward()

    names_with_grad = {name for name, param in layer.named_parameters() if param.grad is not None}
    expected = {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "lr_proj.weight",
        "mu_proj.weight",
        "gate_proj.weight",
        "out_proj.weight",
        "q_norm.weight",
        "k_norm.weight",
        "out_norm.weight",
        "init_W_gate",
        "init_W_up",
        "init_W_down",
    }
    missing = expected - names_with_grad
    assert not missing
    assert x.grad is not None


def test_retrieve_shape_and_formula_residual_when_fast_weights_zero():
    layer = make_layer()
    q = torch.randn(2, 5, layer.n_heads, layer.head_dim)
    W_gate = torch.zeros(2, layer.n_heads, layer.memory_ffn_dim, layer.head_dim)
    W_up = torch.zeros_like(W_gate)
    W_down = torch.zeros(2, layer.n_heads, layer.head_dim, layer.memory_ffn_dim)
    out = layer.retrieve(q, W_gate, W_up, W_down)
    assert out.shape == q.shape
    assert torch.allclose(out, q)


def test_memory_layer_rejects_bad_hidden_size():
    layer = make_layer()
    with pytest.raises(ValueError):
        layer(torch.randn(1, 3, 23))


def test_memory_layer_config_dim_validation():
    cfg = AllMemConfig(mem_dim=18, n_mem_heads=4)
    with pytest.raises(ValueError):
        AllMemMemoryLayer.from_dims(
            hidden_size=24,
            num_attention_heads=6,
            num_key_value_heads=4,
            allmem_config=cfg,
        )


def test_detached_debug_mode_still_runs_backward_to_output_branch():
    layer = make_layer(detach_inner_update=True)
    x = torch.randn(1, 5, 24, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert layer.out_proj.weight.grad is not None
    assert layer.gate_proj.weight.grad is not None
    assert x.grad is not None
