# ALLMEM 复现进度记录

> 这个文件记录每一步实际做了什么、验证了什么、当前停在哪里。涉及下载模型、下载数据、安装依赖、长时间训练/评测的任务，由用户手动执行或确认后再执行。

## Step 0：计划文件与工程边界

状态：已完成。

完成内容：

- 重写 `allmem_reproduction_codex_guide.md`。
- 将复现拆成 Step 0 到 Step 8。
- 明确每一步完成后暂停，等待用户说“继续”。
- 明确接口、维度、chunk 顺序、mask 规则、冻结策略和后续 DeltaMem/AHN 对比接口。

验证：

- 用 UTF-8 读取确认计划文件内容正常。

备注：

- 未写模型代码。

## Step 1：最小工程骨架

状态：已完成。

完成内容：

- 新增 `allmem/__init__.py`。
- 新增 `allmem/configuration_allmem.py`，实现 `AllMemConfig`。
- 新增 `allmem/modules/rmsnorm.py`，实现 `RMSNorm` 和 `HeadwiseRMSNorm`。
- 新增 `allmem/modules/masks.py`，实现 SWA sink bool/additive mask。
- 新增 `tests/conftest.py`，保证本地 pytest 可以导入 `allmem`。
- 新增 `tests/test_masks_and_norms.py`。

验证：

```text
pytest tests/test_masks_and_norms.py
9 passed
```

备注：

- pytest cache 在当前 Windows 环境有 warning，不影响测试结果。

## Step 2：独立 AllMemMemoryLayer

状态：已完成。

完成内容：

- 新增 `allmem/modules/memory_layer.py`。
- 实现 `CausalDepthwiseConv1d`。
- 实现独立 `AllMemMemoryLayer`：
  - q/k/v projection
  - 可选 causal depthwise conv
  - q/k RMSNorm + L2 normalize
  - nonlinear FastSwiGLU retrieve
  - chunk-wise `read -> normalize -> update`
  - dynamic `eta/mu`
  - output HeadwiseRMSNorm + output projection + gate
- 新增 `tests/test_memory_layer.py`。

验证：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py
15 passed
```

备注：

- 默认 `detach_inner_update=False`，保留可微 inner update。
- `detach_inner_update=True` 只作为 debug 模式，不建议正式训练使用。

## Step 3：Sliding Window Attention 包装层

状态：已完成。

完成内容：

- 新增 `allmem/modules/sliding_window_attention.py`。
- 新增 `tests/test_sliding_window_attention.py`。
- 第一版不下载模型、不依赖真实 Qwen import。
- 使用假 attention module 测试 q/k/v/o projection、GQA repeat、SWA sink mask、可选 RoPE 注入。
- 实现 `SlidingWindowAttentionWithSinks`：
  - 复用传入 attention module 的 `q_proj/k_proj/v_proj/o_proj`
  - 支持 GQA 的 KV head repeat
  - 支持 bool/additive/padding attention mask 合并
  - 支持外部传入 `position_embeddings=(cos, sin)` 做 RoPE
  - 第一版明确不支持 `past_key_value/use_cache`

验证：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py tests/test_sliding_window_attention.py
21 passed
```

当前发现：

- 本地 `transformers==4.57.0`。
- 直接 import `transformers.models.qwen2.modeling_qwen2` 会触发本机 torchvision `nms` 注册错误。
- 因此 Step 3 先实现版本无关包装层；Step 4 接真实 Qwen 层时再按实际环境适配。

备注：

- 没有下载模型、数据或依赖。
- 没有实现增量 SWA cache；该部分留到后续 cache step。

## Step 4：AllMemDecoderLayer 和 Qwen 层替换

状态：已完成。

完成内容：

- 新增 `allmem/modeling_allmem.py`。
- 实现 `AllMemDecoderLayer`：
  - 原 `input_layernorm` 作为 SWA 分支 norm。
  - 新增 `input_layernorm_mem` 作为 memory 分支 norm。
  - 使用 `SlidingWindowAttentionWithSinks` 包装原 attention projections。
  - 使用 `AllMemMemoryLayer` 作为长期 memory 分支。
  - 新增逐 channel `alpha`，默认初始化为 0。
  - 复用原 `post_attention_layernorm` 和 `mlp`。
- 新增 `allmem/convert_qwen_to_allmem.py`。
- 实现：
  - `get_decoder_layers(model)`
  - `convert_qwen_to_allmem(model, allmem_config)`
  - `freeze_for_allmem(model)`
  - `iter_trainable_parameter_names(model)`
  - `parameter_count_summary(model)`
- 新增 `tests/test_convert_qwen.py`，用 fake Qwen-style model 验证替换和冻结逻辑。
- 修正 `AllMemMemoryLayer` 在 `torch.no_grad()` 下的内部 fast-weight update：推理时仍可用 `torch.enable_grad()` 对 fast weights 求内部梯度，但不创建 outer graph。

验证：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py tests/test_sliding_window_attention.py tests/test_convert_qwen.py
27 passed
```

备注：

- 仍未下载或加载真实 0.6B 模型。
- 当前 `SlidingWindowAttentionWithSinks` 暂不支持 `use_cache/past_key_value`，所以真实生成前还需要后续 cache step。
- Step 4 只证明 Qwen-like 结构替换、forward/backward、冻结策略在 fake model 上跑通。

## Step 5：0.6B smoke test 脚本

状态：已完成脚本；真实 0.6B 运行应迁移到 GPU 服务器。

完成内容：

- 新增 `scripts/smoke_allmem_0_6b.py`。
- 新增 `tests/test_smoke_script.py`。
- smoke 脚本支持：
  - `--base-model` 指向 HuggingFace repo id 或服务器本地模型路径。
  - `--local-files-only`，避免服务器没有授权时意外下载。
  - `--device cuda/cuda:0/cpu`。
  - `--dtype float32/float16/bfloat16`。
  - `--seq-len/--batch-size/window/sinks/chunk/mem-dim`。
  - 转换模型、冻结参数、打印 trainable 参数摘要。
  - 随机 token forward。
  - 可选 backward，检查 `alpha` 和 memory 参数有梯度。

本地验证：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py tests/test_sliding_window_attention.py tests/test_convert_qwen.py tests/test_smoke_script.py
28 passed
```

没有在本地做的事：

- 没有下载 Qwen3-0.6B。
- 没有加载真实 0.6B。
- 没有跑 GPU forward/backward。
- 没有跑数据集。

从这一点开始的服务器建议：

1. 把当前工程目录迁移到 GPU 服务器。
2. 在服务器准备 Python 环境，至少需要：

```text
torch
transformers
pytest
```

3. 在服务器下载或放置 base model。建议先由用户手动执行，二选一：

```text
# 方案 A：使用 HuggingFace 自动下载
Qwen/Qwen3-0.6B

# 方案 B：提前下载到本地路径
/path/to/Qwen3-0.6B
```

4. 服务器上先跑轻量单元测试：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py tests/test_sliding_window_attention.py tests/test_convert_qwen.py tests/test_smoke_script.py
```

5. 再跑真实 0.6B smoke。若模型已经在本地：

```text
python scripts/smoke_allmem_0_6b.py --base-model /path/to/Qwen3-0.6B --local-files-only --device cuda --dtype bfloat16 --seq-len 128 --batch-size 1 --window-size 32 --num-sinks 4 --chunk-size 16
```

若允许服务器从 HuggingFace 下载：

```text
python scripts/smoke_allmem_0_6b.py --base-model Qwen/Qwen3-0.6B --device cuda --dtype bfloat16 --seq-len 128 --batch-size 1 --window-size 32 --num-sinks 4 --chunk-size 16
```

备注：

- 当前真实 Qwen import 在本地遇到 torchvision `nms` 环境问题；服务器环境需要特别留意 `torch/torchvision/transformers` 版本匹配。
- 真实 smoke 仍是短序列 forward/backward，不是训练，也不跑数据集。
- 当前 `use_cache=False`，因此 smoke 脚本不做 generation。

## Step 6：最小蒸馏训练 step

状态：已完成。

完成内容：

- 新增 `allmem/data/__init__.py`。
- 新增 `allmem/data/collator.py`。
- 实现 `DataCollatorForAllMemDistill`：
  - right padding `input_ids`
  - 生成 `attention_mask`
  - padding `response_mask`
  - 如果样本没有 `response_mask`，默认非 padding token 都算 response
- 新增 `allmem/train_distill.py`。
- 实现：
  - `shift_logits_and_mask`
  - `distill_kl_loss`
  - `RuntimeAllMemConfig`
  - `sample_runtime_allmem_config`
  - `apply_runtime_allmem_config`
  - `distill_train_step`
- 新增 `tests/test_distill_loss.py`。

关键约束：

- 默认做 next-token shift：`student_logits[:, :-1]` 对齐 `response_mask[:, 1:]`。
- KL 只在 response token 上计算。
- `response_mask` shift 后为空会抛出 `ValueError`，避免静默 NaN。
- teacher 在 `distill_train_step` 内部强制 `eval()` 并 `torch.no_grad()`。
- 随机 `window_size/num_sinks/chunk_size` 已做成可选 runtime config，默认不启用。

本地验证：

```text
pytest tests/test_masks_and_norms.py tests/test_memory_layer.py tests/test_sliding_window_attention.py tests/test_convert_qwen.py tests/test_smoke_script.py tests/test_distill_loss.py
36 passed
```

没有在本地做的事：

- 没有加载真实 teacher/student。
- 没有跑真实数据集。
- 没有长时间训练。

后续说明：

- Step 7 将进入服务器训练配置文件和启动脚本。
- 从 Step 7 开始，真实模型、真实数据、DeepSpeed、长时间训练都应在 GPU 服务器执行。
