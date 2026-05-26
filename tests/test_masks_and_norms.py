import pytest
import torch

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.masks import build_swa_sink_additive_mask, build_swa_sink_mask
from allmem.modules.rmsnorm import HeadwiseRMSNorm, RMSNorm


def visible_keys(mask, query_idx):
    return (~mask[query_idx]).nonzero(as_tuple=False).flatten().tolist()


def test_swa_mask_no_sinks_window_one():
    mask = build_swa_sink_mask(seq_len=5, num_sinks=0, window_size=1)
    assert [visible_keys(mask, i) for i in range(5)] == [[0], [1], [2], [3], [4]]


def test_swa_mask_with_sinks_and_window():
    mask = build_swa_sink_mask(seq_len=8, num_sinks=2, window_size=3)
    assert visible_keys(mask, 0) == [0]
    assert visible_keys(mask, 1) == [0, 1]
    assert visible_keys(mask, 2) == [0, 1, 2]
    assert visible_keys(mask, 5) == [0, 1, 3, 4, 5]
    assert visible_keys(mask, 7) == [0, 1, 5, 6, 7]


def test_swa_mask_full_window_matches_causal():
    seq_len = 6
    mask = build_swa_sink_mask(seq_len=seq_len, num_sinks=0, window_size=seq_len)
    expected_visible = [[j for j in range(i + 1)] for i in range(seq_len)]
    assert [visible_keys(mask, i) for i in range(seq_len)] == expected_visible


def test_swa_mask_sinks_larger_than_sequence():
    mask = build_swa_sink_mask(seq_len=4, num_sinks=99, window_size=1)
    assert [visible_keys(mask, i) for i in range(4)] == [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]


def test_swa_additive_mask_uses_dtype_min():
    mask = build_swa_sink_additive_mask(4, 0, 1, dtype=torch.float32)
    assert mask.shape == (4, 4)
    assert mask[2, 2].item() == 0.0
    assert mask[2, 1].item() == torch.finfo(torch.float32).min


def test_rmsnorm_shape_and_backward():
    norm = RMSNorm(7)
    x = torch.randn(2, 3, 7, requires_grad=True)
    y = norm(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
    assert norm.weight.grad is not None


def test_headwise_rmsnorm_flat_and_head_shapes():
    norm = HeadwiseRMSNorm(num_heads=4, head_dim=8)
    x_flat = torch.randn(2, 5, 32, requires_grad=True)
    y_flat = norm(x_flat)
    assert y_flat.shape == x_flat.shape

    x_heads = x_flat.detach().reshape(2, 5, 4, 8).requires_grad_(True)
    y_heads = norm(x_heads)
    assert y_heads.shape == x_heads.shape

    (y_flat.sum() + y_heads.sum()).backward()
    assert x_flat.grad is not None
    assert x_heads.grad is not None
    assert norm.weight.grad is not None


def test_headwise_rmsnorm_rejects_bad_shape():
    norm = HeadwiseRMSNorm(num_heads=4, head_dim=8)
    with pytest.raises(ValueError):
        norm(torch.randn(2, 5, 31))


def test_allmem_config_validation_and_dims():
    cfg = AllMemConfig(mem_dim=512, n_mem_heads=8, memory_ffn_dim=None)
    cfg.validate()
    assert cfg.memory_head_dim() == 64
    assert cfg.memory_ffn_hidden_dim() == 256

    with pytest.raises(ValueError):
        AllMemConfig(mem_dim=510, n_mem_heads=8).validate()
