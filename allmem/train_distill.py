"""Minimal teacher/student distillation utilities for ALLMEM."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from allmem.modeling_allmem import AllMemDecoderLayer


def shift_logits_and_mask(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    shift: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits and teacher_logits shapes must match, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if response_mask.shape != student_logits.shape[:2]:
        raise ValueError(
            f"response_mask shape must be {tuple(student_logits.shape[:2])}, got {tuple(response_mask.shape)}"
        )
    if shift:
        if student_logits.shape[1] < 2:
            raise ValueError("sequence length must be >= 2 when shift=True")
        return student_logits[:, :-1], teacher_logits[:, :-1], response_mask[:, 1:]
    return student_logits, teacher_logits, response_mask


def distill_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    shift: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Response-only KL loss from teacher distribution to student distribution."""

    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    student_logits, teacher_logits, response_mask = shift_logits_and_mask(
        student_logits,
        teacher_logits,
        response_mask,
        shift=shift,
    )
    mask = response_mask.to(device=student_logits.device, dtype=student_logits.dtype)
    denom = mask.sum()
    if denom.item() <= 0:
        raise ValueError("response_mask selects zero tokens after shifting")

    teacher_probs = F.softmax(teacher_logits.float() / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    kl_per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    loss = (kl_per_token.to(mask.dtype) * mask).sum() / denom.clamp_min(eps)
    return loss * (temperature**2)


@dataclass
class RuntimeAllMemConfig:
    window_size: int
    num_sinks: int
    chunk_size: int


def sample_runtime_allmem_config(
    *,
    window_choices: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    sink_min: int = 0,
    sink_max: int = 256,
    chunk_choices: tuple[int, ...] = (512, 1024, 2048, 4096),
    rng: Optional[random.Random] = None,
) -> RuntimeAllMemConfig:
    rng = rng or random
    if sink_min < 0 or sink_max < sink_min:
        raise ValueError("invalid sink range")
    return RuntimeAllMemConfig(
        window_size=rng.choice(window_choices),
        num_sinks=rng.randint(sink_min, sink_max),
        chunk_size=rng.choice(chunk_choices),
    )


def apply_runtime_allmem_config(model: torch.nn.Module, runtime_config: RuntimeAllMemConfig) -> None:
    """Apply sampled SWA/memory runtime sizes to every converted decoder layer."""

    for module in model.modules():
        if isinstance(module, AllMemDecoderLayer):
            module.self_attn_swa.window_size = runtime_config.window_size
            module.self_attn_swa.num_sinks = runtime_config.num_sinks
            module.memory.chunk_size = runtime_config.chunk_size


def get_logits(output: Any) -> torch.Tensor:
    logits = getattr(output, "logits", None)
    if logits is not None:
        return logits
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise ValueError("model output must expose .logits or be a tuple/list whose first item is logits")


def distill_train_step(
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: Optional[torch.optim.Optimizer] = None,
    temperature: float = 1.0,
    shift: bool = True,
    runtime_config: Optional[RuntimeAllMemConfig] = None,
) -> torch.Tensor:
    """Run one minimal response-only KL distillation step.

    If ``optimizer`` is provided, this function zeroes gradients, backprops, and
    steps the optimizer. Otherwise it only returns a differentiable loss.
    """

    if runtime_config is not None:
        apply_runtime_allmem_config(student, runtime_config)

    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    response_mask = batch["response_mask"]

    teacher.eval()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        teacher_logits = get_logits(teacher(input_ids=input_ids, attention_mask=attention_mask, use_cache=False))

    student_logits = get_logits(student(input_ids=input_ids, attention_mask=attention_mask, use_cache=False))
    loss = distill_kl_loss(
        student_logits,
        teacher_logits,
        response_mask,
        temperature=temperature,
        shift=shift,
    )
    if optimizer is not None:
        loss.backward()
        optimizer.step()
    return loss
