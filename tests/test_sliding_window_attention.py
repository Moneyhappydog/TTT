import torch
from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.modules.sliding_window_attention import SlidingWindowAttentionWithSinks


class FakeQwenAttention(nn.Module):
    def __init__(self, hidden_size=16, num_heads=4, num_kv_heads=2):
        super().__init__()
        head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)


def make_swa(window_size=3, num_sinks=1):
    cfg = AllMemConfig(window_size=window_size, num_sinks=num_sinks)
    attention = FakeQwenAttention()
    return SlidingWindowAttentionWithSinks.from_dims(
        attention,
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        allmem_config=cfg,
    )


def test_swa_attention_output_shape_and_backward():
    swa = make_swa(window_size=3, num_sinks=1)
    x = torch.randn(2, 7, 16, requires_grad=True)
    out, attn_probs, cache = swa(x, output_attentions=True)
    assert out.shape == x.shape
    assert attn_probs.shape == (2, 4, 7, 7)
    assert cache is None
    out.square().mean().backward()
    assert x.grad is not None
    assert swa.q_proj.weight.grad is not None
    assert swa.k_proj.weight.grad is not None
    assert swa.v_proj.weight.grad is not None
    assert swa.o_proj.weight.grad is not None


def test_swa_attention_respects_sink_and_window_mask():
    swa = make_swa(window_size=2, num_sinks=1)
    x = torch.randn(1, 5, 16)
    _, probs, _ = swa(x, output_attentions=True)
    visible_last = (probs[0, 0, 4] > 0).nonzero(as_tuple=False).flatten().tolist()
    assert visible_last == [0, 3, 4]


def test_swa_full_window_matches_causal_visibility():
    swa = make_swa(window_size=8, num_sinks=0)
    x = torch.randn(1, 5, 16)
    _, probs, _ = swa(x, output_attentions=True)
    for i in range(5):
        visible = (probs[0, 0, i] > 0).nonzero(as_tuple=False).flatten().tolist()
        assert visible == list(range(i + 1))


def test_swa_combines_padding_attention_mask():
    swa = make_swa(window_size=8, num_sinks=0)
    x = torch.randn(1, 5, 16)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0]])
    _, probs, _ = swa(x, attention_mask=attention_mask, output_attentions=True)
    visible_last = (probs[0, 0, 4] > 0).nonzero(as_tuple=False).flatten().tolist()
    assert visible_last == [0, 1, 2]


def test_swa_accepts_rope_position_embeddings():
    swa = make_swa(window_size=4, num_sinks=0)
    x = torch.randn(1, 4, 16)
    head_dim = 4
    cos = torch.ones(1, 4, head_dim)
    sin = torch.zeros(1, 4, head_dim)
    out, _, _ = swa(x, position_embeddings=(cos, sin))
    assert out.shape == x.shape


def test_swa_cache_is_deferred():
    swa = make_swa()
    x = torch.randn(1, 3, 16)
    try:
        swa(x, use_cache=True)
    except NotImplementedError as exc:
        assert "deferred" in str(exc)
    else:
        raise AssertionError("expected NotImplementedError")
