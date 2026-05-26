from types import SimpleNamespace

import pytest
import torch
from torch import nn

from allmem.data.collator import DataCollatorForAllMemDistill
from allmem.train_distill import (
    RuntimeAllMemConfig,
    apply_runtime_allmem_config,
    distill_kl_loss,
    distill_train_step,
    sample_runtime_allmem_config,
    shift_logits_and_mask,
)
from tests.test_convert_qwen import FakeCausalLM, make_allmem_config
from allmem.convert_qwen_to_allmem import convert_qwen_to_allmem


class TinyLogitModel(nn.Module):
    def __init__(self, vocab_size=11):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 8)
        self.proj = nn.Linear(8, vocab_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        return SimpleNamespace(logits=self.proj(self.embed(input_ids)))


def test_distill_kl_loss_matches_zero_when_logits_identical():
    logits = torch.randn(2, 5, 13)
    response_mask = torch.zeros(2, 5)
    response_mask[:, 2:] = 1
    loss = distill_kl_loss(logits, logits.clone(), response_mask)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_shift_uses_next_token_response_mask():
    student = torch.randn(1, 4, 3)
    teacher = torch.randn(1, 4, 3)
    response_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    shifted_student, _, shifted_mask = shift_logits_and_mask(student, teacher, response_mask, shift=True)
    assert shifted_student.shape == (1, 3, 3)
    assert shifted_mask.tolist() == [[0.0, 1.0, 1.0]]


def test_distill_kl_loss_rejects_empty_response_mask_after_shift():
    student = torch.randn(1, 4, 3)
    teacher = torch.randn(1, 4, 3)
    response_mask = torch.zeros(1, 4)
    with pytest.raises(ValueError, match="zero tokens"):
        distill_kl_loss(student, teacher, response_mask)


def test_collator_pads_input_attention_and_response_mask():
    collator = DataCollatorForAllMemDistill(pad_token_id=99)
    batch = collator(
        [
            {"input_ids": [1, 2, 3], "response_mask": [0, 1, 1]},
            {"input_ids": [4, 5]},
        ]
    )
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 99]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["response_mask"].tolist() == [[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]]


def test_collator_rejects_bad_response_mask_length():
    collator = DataCollatorForAllMemDistill()
    with pytest.raises(ValueError):
        collator([{"input_ids": [1, 2, 3], "response_mask": [1, 1]}])


def test_distill_train_step_updates_student_not_teacher():
    torch.manual_seed(0)
    teacher = TinyLogitModel()
    student = TinyLogitModel()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "response_mask": torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]]),
    }
    teacher_before = [param.detach().clone() for param in teacher.parameters()]
    student_before = [param.detach().clone() for param in student.parameters()]
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    loss = distill_train_step(teacher=teacher, student=student, batch=batch, optimizer=optimizer)
    assert loss.item() >= 0
    assert all(torch.equal(before, after) for before, after in zip(teacher_before, teacher.parameters()))
    assert any(not torch.equal(before, after) for before, after in zip(student_before, student.parameters()))


def test_runtime_config_applies_to_allmem_layers():
    model = convert_qwen_to_allmem(FakeCausalLM(num_layers=2), make_allmem_config())
    runtime = RuntimeAllMemConfig(window_size=7, num_sinks=3, chunk_size=5)
    apply_runtime_allmem_config(model, runtime)
    for layer in model.model.layers:
        assert layer.self_attn_swa.window_size == 7
        assert layer.self_attn_swa.num_sinks == 3
        assert layer.memory.chunk_size == 5


def test_sample_runtime_config_is_deterministic_with_rng():
    import random

    rng = random.Random(123)
    cfg = sample_runtime_allmem_config(
        window_choices=(4,),
        sink_min=2,
        sink_max=2,
        chunk_choices=(8,),
        rng=rng,
    )
    assert cfg == RuntimeAllMemConfig(window_size=4, num_sinks=2, chunk_size=8)
