"""Smoke test for converting a Qwen-like 0.6B model to ALLMEM.

Run this on the GPU server after the base model is available locally or the
server has permission to download it. This script intentionally avoids
generation because the current SWA wrapper does not yet implement cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from allmem.configuration_allmem import AllMemConfig
from allmem.convert_qwen_to_allmem import (
    convert_qwen_to_allmem,
    freeze_for_allmem,
    iter_trainable_parameter_names,
    parameter_count_summary,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ALLMEM 0.6B smoke test")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B", help="HF repo id or local model path")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--num-sinks", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--mem-dim", type=int, default=512)
    parser.add_argument("--n-mem-heads", type=int, default=None)
    parser.add_argument("--memory-ffn-dim", type=int, default=None)
    parser.add_argument("--no-conv1d", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download from HuggingFace")
    parser.add_argument("--skip-backward", action="store_true")
    return parser


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping[name]


def make_allmem_config(args: argparse.Namespace) -> AllMemConfig:
    return AllMemConfig(
        base_model_name_or_path=args.base_model,
        window_size=args.window_size,
        num_sinks=args.num_sinks,
        chunk_size=args.chunk_size,
        mem_dim=args.mem_dim,
        n_mem_heads=args.n_mem_heads,
        memory_ffn_dim=args.memory_ffn_dim,
        use_conv1d=not args.no_conv1d,
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.seq_len < 1:
        raise ValueError("--seq-len must be >= 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    make_allmem_config(args).validate(num_key_value_heads=args.n_mem_heads or 1)


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_args(args)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    dtype = dtype_from_name(args.dtype)
    model_path = Path(args.base_model)
    local_files_only = args.local_files_only or model_path.exists()

    print(f"Loading base model: {args.base_model}")
    print(f"local_files_only={local_files_only}, dtype={dtype}, device={device}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        local_files_only=local_files_only,
    )

    allmem_config = make_allmem_config(args)
    model = convert_qwen_to_allmem(model, allmem_config)
    model = freeze_for_allmem(model)
    model.to(device)
    model.train()

    summary = parameter_count_summary(model)
    trainable_names = list(iter_trainable_parameter_names(model))
    print(f"Parameter count: {summary}")
    print("Trainable parameter name samples:")
    for name in trainable_names[:30]:
        print(f"  {name}")
    if len(trainable_names) > 30:
        print(f"  ... ({len(trainable_names)} trainable tensors total)")

    vocab_size = int(model.config.vocab_size)
    input_ids = torch.randint(0, vocab_size, (args.batch_size, args.seq_len), device=device)
    attention_mask = torch.ones_like(input_ids)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits
    print(f"logits shape: {tuple(logits.shape)}")
    assert logits.shape[:2] == input_ids.shape

    if not args.skip_backward:
        labels = input_ids[:, 1:].contiguous()
        shifted_logits = logits[:, :-1].contiguous().float()
        loss = F.cross_entropy(shifted_logits.view(-1, shifted_logits.shape[-1]), labels.view(-1))
        print(f"smoke CE loss: {loss.item():.6f}")
        loss.backward()
        has_alpha_grad = any(param.grad is not None for name, param in model.named_parameters() if name.endswith("alpha"))
        has_memory_grad = any(param.grad is not None for name, param in model.named_parameters() if ".memory." in name)
        print(f"alpha grad present: {has_alpha_grad}")
        print(f"memory grad present: {has_memory_grad}")
        assert has_alpha_grad
        assert has_memory_grad

    print("ALLMEM smoke test finished.")
    if tokenizer.pad_token_id is None:
        print("Tokenizer has no pad_token_id; this is fine for the random smoke test.")


if __name__ == "__main__":
    main()
