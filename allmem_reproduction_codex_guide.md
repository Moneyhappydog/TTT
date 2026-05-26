# ALLMEM 论文复现计划

> 目标：复现 `AllMem: A Memory-centric Recipe for Efficient Long-context Modeling` 的可训练工程版本。先跑通 Qwen3/Qwen2 类 0.6B 模型的 ALLMEM 结构与 smoke test，再逐步补训练、蒸馏、长上下文评测，并为后续和 DeltaMem、AHN 对比预留统一接口。
>
> 工作方式：每完成一个 Step 就暂停，等待用户明确说“继续”后再进入下一步。不要一次性写完所有代码。

---

## 0. 论文机制摘要

ALLMEM 把 decoder-only Transformer 的每层 token mixer 改成两个并联分支：

```text
hidden_states
  ├─ RMSNorm ─ Sliding Window Attention + attention sinks ─┐
  └─ RMSNorm ─ TTT nonlinear memory ─ alpha gate ───────────┤
                                                            + residual
  └─ RMSNorm ─ original MLP / SwiGLU ─ residual
```

核心思想：

- `SWA + sinks` 保留短距离精确注意力：每个 token 只看前 `num_sinks` 个 sink token 和最近 `window_size` 个 token。
- `TTT memory` 负责长期信息：把历史压缩进每层每头固定大小的 nonlinear fast weights。
- `alpha` 是逐 hidden channel 的可训练门控，初始化为 0，保证初始模型退化为 SWA 分支，避免随机 memory 破坏原模型。
- 推理 cache 理论上由 `sink KV + rolling window KV + fixed memory weights` 组成，不随总上下文长度线性增长。
- 训练策略是冻结原模型大部分参数，只训练 memory meta-parameters 和 `alpha`，使用 teacher/student KL 蒸馏。

重要复现约束：

- Memory 分支不加 RoPE；RoPE 只用于 SWA。
- 每个 chunk 必须 `read -> normalize -> update`，不能先 update 再 read，避免同 chunk 未来信息泄漏。
- 正式训练需要 outer-loop 梯度能传到 memory meta-parameters；最小调试版可以先用近似实现，但必须在代码和文档里标注。

---

## 1. 分步执行总览

### Step 0：计划文件与工程边界

状态：当前步骤。

交付物：

- 整理并修改本计划文件。
- 明确复现顺序、暂停点、接口与维度约束。
- 不写模型代码。

完成后暂停：等待用户说“继续”。

### Step 1：创建最小工程骨架

交付物：

```text
allmem/
  __init__.py
  configuration_allmem.py
  modules/
    __init__.py
    rmsnorm.py
    masks.py
tests/
  test_masks_and_norms.py
```

范围：

- 只写配置、RMSNorm、HeadwiseRMSNorm、SWA mask。
- 不接 HuggingFace 模型。
- 不写 memory inner loop。

验证：

- `pytest tests/test_masks_and_norms.py`
- 检查 `build_swa_sink_mask` 的可见 token 是否符合 sink + window 规则。

完成后暂停。

### Step 2：实现 Memory Layer 的独立最小版

交付物：

```text
allmem/modules/memory_layer.py
tests/test_memory_layer.py
```

范围：

- 独立 `AllMemMemoryLayer`，输入输出均为 hidden states。
- 支持 batch/seq/chunk 维度。
- 先使用 PyTorch autograd 计算 inner-loop 梯度，保证逻辑正确。
- 明确标注是否 detach，以及 detach 对正式训练的影响。

验证：

- 输入 `[B, T, H]`，输出 `[B, T, H]`。
- `loss.backward()` 后，memory projections、norm、gate、out_proj、init fast weights 至少有梯度。
- `chunk_size` 不能整除 `T` 时也能跑。

完成后暂停。

### Step 3：实现 Sliding Window Attention 包装层

交付物：

```text
allmem/modules/sliding_window_attention.py
tests/test_sliding_window_attention.py
```

范围：

- 复用 Qwen attention 的 `q_proj/k_proj/v_proj/o_proj`、head 配置和 RoPE 调用方式。
- 第一版只支持 prefill/full forward，不做高性能增量 cache。
- attention mask 使用显式 causal + sink + sliding window mask。

验证：

- 输出 shape 与原 attention 一致。
- 当 `window_size >= seq_len` 且 `num_sinks=0` 时，mask 等价 causal attention。
- sink token 在长序列后段仍可见。

完成后暂停。

### Step 4：实现 AllMemDecoderLayer 和 Qwen 层替换

交付物：

```text
allmem/modeling_allmem.py
allmem/convert_qwen_to_allmem.py
tests/test_convert_qwen.py
```

范围：

- 包装单层 Qwen decoder layer：
  - 原 `input_layernorm` 给 SWA 分支。
  - 新增 `input_layernorm_mem` 给 memory 分支。
  - 原 `post_attention_layernorm` 和 `mlp` 复用。
  - 新增 `alpha: [hidden_size]`，初始化为 0。
- 写 `convert_qwen_to_allmem(model, allmem_config)`，替换 `model.model.layers[i]`。
- 写 `freeze_for_allmem(model)`，冻结原 attention/MLP，只训练 memory、memory norm、alpha。

验证：

- 使用随机小 Qwen 配置或本地可加载的小模型做 forward。
- `alpha=0` 时，初始 token mixer 只由 SWA 分支贡献。
- backward 能传到 `alpha` 和 memory 参数。

完成后暂停。

### Step 5：0.6B smoke test 脚本

交付物：

```text
scripts/smoke_allmem_0_6b.py
```

范围：

- 从 HuggingFace 或本地路径加载 base model。
- 转换成 ALLMEM student。
- 构造随机输入或极短 prompt。
- 跑 forward/backward。

推荐 smoke 参数：

```text
batch_size = 1
seq_len = 128
window_size = 32
num_sinks = 4
chunk_size = 16
mem_dim = 512
```

验证：

- logits shape 为 `[B, T, vocab_size]`。
- KL/CE 任一标量 loss 可 backward。
- 打印 trainable 参数数量和名称摘要。

完成后暂停。

### Step 6：最小蒸馏训练 step

交付物：

```text
allmem/train_distill.py
allmem/data/collator.py
tests/test_distill_loss.py
```

范围：

- teacher: 原始 full attention 模型。
- student: ALLMEM 模型。
- 实现 response-only KL loss。
- 实现 `attention_mask/input_ids/labels/response_mask` collator。
- 支持每 step 随机采样 `window_size/num_sinks/chunk_size`，但默认先关闭随机，便于 debug。

验证：

- teacher no-grad。
- `response_mask.sum()==0` 时明确报错或跳过，不能产生 NaN。
- loss 对非 response token 不计入。

完成后暂停。

### Step 7：服务器训练配置

交付物：

```text
configs/allmem_qwen3_0_6b.yaml
configs/deepspeed_zero2.json
scripts/train_allmem_0_6b.sh
```

范围：

- 只准备配置，不在本地下载大模型或大数据。
- 支持本地路径和 HF repo 两种 base model 输入。
- 支持 fp16/bf16、gradient checkpointing、DeepSpeed ZeRO-2。

论文级目标：

```text
optimizer = AdamW
max_lr = 1e-4
scheduler = warmup-stable-decay
0.6B token budget = 3M tokens
long context = 24K
short context = 4K
loss = KL only
```

完成后暂停。

### Step 8：评测与对比实验接口

交付物：

```text
allmem/eval/
  longbench.py
  infinitebench.py
  synthetic_retrieval.py
allmem/baselines/
  swa_only.py
  deltamem_adapter.py
  ahn_adapter.py
```

范围：

- 先写统一 `LongContextModelAdapter` 接口。
- ALLMEM、SWA-only、DeltaMem、AHN 都通过同一 generate/evaluate 入口。
- 先支持合成 needle/retrieval，再接 LongBench/InfiniteBench。

完成后暂停。

---

## 2. 配置与维度约束

配置类建议：

```python
@dataclass
class AllMemConfig:
    base_model_name_or_path: str
    window_size: int = 2048
    num_sinks: int = 128
    chunk_size: int = 2048
    mem_dim: int = 512
    n_mem_heads: Optional[int] = None
    memory_ffn_dim: Optional[int] = None
    conv_kernel_size: int = 3
    use_conv1d: bool = True
    alpha_init: float = 0.0
    inner_create_graph: bool = True
    detach_inner_update: bool = False
    freeze_swa: bool = True
    freeze_mlp: bool = True
    freeze_base_norms: bool = True
```

不要硬编码 Qwen3-0.6B 的层数、hidden size、head 数；必须从 `AutoConfig` 读取：

```text
H = hidden_size
num_heads = num_attention_heads
num_kv_heads = num_key_value_heads
head_dim = hidden_size // num_attention_heads
n_mem_heads = allmem_config.n_mem_heads or num_key_value_heads
Dmem = allmem_config.mem_dim
Dh_mem = Dmem // n_mem_heads
```

硬性检查：

- `Dmem % n_mem_heads == 0`，否则直接报错。
- `window_size >= 1`。
- `chunk_size >= 1`。
- `num_sinks >= 0`。
- `num_sinks <= seq_len` 时正常；`num_sinks > seq_len` 时按 `min(num_sinks, seq_len)` 处理。

Memory 输入输出：

```text
x:      [B, T, H]
q/k/v:  [B, T, N, Dh_mem]
eta:    [B, T, N]
mu:     [B, T, N]
y_mem:  [B, T, H]
```

Fast weights：

```text
F = memory_ffn_dim or 4 * Dh_mem
W_gate: [B, N, F, Dh_mem]
W_up:   [B, N, F, Dh_mem]
W_down: [B, N, Dh_mem, F]
M_gate/M_up/M_down: same shape as W_*
```

SWA 输入输出必须对齐 HuggingFace Qwen attention：

```text
hidden_states:  [B, T, H]
attention_mask: HF 版本相关，内部需要统一成 additive 或 bool mask
position_ids:   [B, T]
output:         [B, T, H]
past_key_value: 第一版可以不支持，后续 cache step 再补
```

---

## 3. Decoder Layer 目标接口

目标结构：

```python
class AllMemDecoderLayer(nn.Module):
    def __init__(self, qwen_layer: nn.Module, hf_config, allmem_config: AllMemConfig, layer_idx: int):
        ...

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        **kwargs,
    ):
        ...
```

第一版返回值应尽量兼容当前 Transformers 的 Qwen decoder layer：

```text
output_attentions=False, use_cache=False:
  (hidden_states,)

use_cache=True:
  (hidden_states, present_key_value)

output_attentions=True:
  暂时可以 raise NotImplementedError，或返回 None attention weights，但必须在测试里固定行为。
```

注意：Transformers 的 Qwen/Qwen2/Qwen3 forward 签名会随版本变动。实现时优先读取本机安装版本源码，适配当前版本，不要凭记忆硬写。

---

## 4. Memory Layer 关键算法

每个 chunk 的顺序：

```text
for chunk j:
  1. y_j = retrieve(q_j, W_{j-1})
  2. W_norm = normalize(W_{j-1})
  3. pred_v = retrieve(k_j, W_norm)
  4. loss_inner = - dot(pred_v, v_j)
  5. grad_W = d loss_inner / d W_norm
  6. eta_j = mean(softplus(lr_proj(x_j)), dim=time)
  7. mu_j = mean(sigmoid(mu_proj(x_j)), dim=time)
  8. M_j = mu_j * M_{j-1} - eta_j * grad_W
  9. W_j = W_{j-1} + M_j
```

Retrieve：

```text
h_gate = q @ W_gate^T
h_in   = q @ W_up^T
a      = silu(h_gate) * h_in
out    = a @ W_down^T + q
```

形状约定：

```python
h_gate = einsum("bcnd,bnfd->bcnf", q, W_gate)
h_in   = einsum("bcnd,bnfd->bcnf", q, W_up)
a      = silu(h_gate) * h_in
out    = einsum("bcnf,bndf->bcnd", a, W_down) + q
```

第一版允许使用 `torch.autograd.grad`。后续优化再替换为论文手写梯度，避免长序列显存爆炸。

---

## 5. SWA + Sink Mask 规则

对 query position `i`，key position `j` 可见当且仅当：

```text
j <= i
and (
  j < num_sinks
  or j >= i - window_size + 1
)
```

bool mask 约定：

```text
True  = masked / invisible
False = visible
```

测试必须覆盖：

- `num_sinks=0`
- `window_size=1`
- `window_size >= seq_len`
- `num_sinks >= seq_len`
- sink 与 sliding window 重叠

---

## 6. 冻结策略

默认冻结：

- 原 attention/SWA 的 q/k/v/o projection。
- 原 MLP / SwiGLU。
- 原 `post_attention_layernorm`。
- 原 `input_layernorm` 是否冻结由 `freeze_base_norms` 控制，默认冻结。

默认训练：

- `input_layernorm_mem`
- `memory.q_proj/k_proj/v_proj`
- `memory.lr_proj/mu_proj`
- `memory.q_norm/k_norm/out_norm`
- `memory.conv*` 如果启用
- `memory.gate_proj/out_proj`
- `memory.init_W_gate/init_W_up/init_W_down`
- `alpha`

检查脚本必须打印：

```text
trainable parameter count
frozen parameter count
top-level trainable name samples
```

---

## 7. 蒸馏训练约束

KL loss：

```python
teacher_probs = softmax(teacher_logits / temperature, dim=-1)
student_log_probs = log_softmax(student_logits / temperature, dim=-1)
kl_per_token = kl_div(student_log_probs, teacher_probs, reduction="none").sum(-1)
loss = (kl_per_token * response_mask).sum() / response_mask.sum().clamp_min(1)
```

约束：

- teacher 必须 `eval()` + `torch.no_grad()`。
- student 可以 `train()`。
- response-only mask 必须与 logits token 对齐；如果做 next-token shift，需要同时 shift logits 和 mask。
- 第一版先固定 `temperature=1.0`。
- 第一版先不混入 CE loss；后续如需要再加 `ce_weight`。

---

## 8. 后续与 DeltaMem / AHN 对比的接口预留

统一接口：

```python
class LongContextModelAdapter(Protocol):
    name: str

    def load(self, model_name_or_path: str, **kwargs):
        ...

    def generate(self, input_ids, attention_mask=None, **gen_kwargs):
        ...

    def reset_cache(self):
        ...

    def cache_summary(self) -> dict:
        ...
```

对比时统一记录：

- 模型参数量。
- trainable 参数量。
- prefill tokens/s。
- decode tokens/s。
- peak GPU memory。
- cache size 随上下文长度变化。
- LongBench/InfiniteBench/LV-Eval 或合成 retrieval 分数。

---

## 9. 当前不能一次性完成的内容

这些内容放到后续步骤，不在 Step 1-5 中强行完成：

- vLLM kernel/cache 适配。
- FlashAttention 高性能 sliding window kernel。
- 论文级 24K/128K 长上下文完整训练。
- LongBench/InfiniteBench 全量评测。
- 手写 inner-loop backward/custom autograd。
- DeltaMem/AHN 完整复现。

---

## 10. 下一步

下一步是 Step 1：创建最小工程骨架，只写配置、norm、mask 和对应测试。完成 Step 1 后暂停，等待用户确认再继续 Step 2。
