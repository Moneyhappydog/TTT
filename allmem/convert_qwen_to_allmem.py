"""Utilities for converting Qwen-like decoder stacks to ALLMEM."""

from __future__ import annotations

from typing import Iterable

from torch import nn

from allmem.configuration_allmem import AllMemConfig
from allmem.modeling_allmem import AllMemDecoderLayer


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return ``model.model.layers`` from a HuggingFace-style causal LM."""

    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise ValueError("expected model.model.layers to be an nn.ModuleList")
    return layers


def convert_qwen_to_allmem(model: nn.Module, allmem_config: AllMemConfig) -> nn.Module:
    """Replace every decoder layer in-place and return ``model``."""

    hf_config = getattr(model, "config", None)
    if hf_config is None:
        raise ValueError("model must expose a HuggingFace-style .config")

    layers = get_decoder_layers(model)
    for layer_idx, layer in enumerate(layers):
        if isinstance(layer, AllMemDecoderLayer):
            continue
        layers[layer_idx] = AllMemDecoderLayer(layer, hf_config, allmem_config, layer_idx=layer_idx)
    setattr(hf_config, "allmem", allmem_config)
    return model


def freeze_for_allmem(model: nn.Module) -> nn.Module:
    """Freeze base parameters and leave ALLMEM memory/meta parameters trainable."""

    trainable_markers = ("memory", "input_layernorm_mem", "alpha")
    for name, param in model.named_parameters():
        param.requires_grad = any(marker in name for marker in trainable_markers)
    return model


def iter_trainable_parameter_names(model: nn.Module) -> Iterable[str]:
    for name, param in model.named_parameters():
        if param.requires_grad:
            yield name


def parameter_count_summary(model: nn.Module) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for param in model.parameters():
        count = param.numel()
        if param.requires_grad:
            trainable += count
        else:
            frozen += count
    return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}
