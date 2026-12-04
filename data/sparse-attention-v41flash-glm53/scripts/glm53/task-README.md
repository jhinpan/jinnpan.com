# Sparse attention with a scored RoPE tail (GLM-5.3 form) for MI355X in FlyDSL

## The operation

DeepSeek Sparse Attention with one shared latent, in the form that GLM-5.3 and DeepSeek-V3.2 use. Every token
attends only to the key-value rows that its row of `topk_indices` selects. A row of `q` and of `kv` has 576
columns: a 512-wide latent and a 64-wide RoPE tail. The score uses all 576 columns. The value is the first 512
columns of the `kv` row. The model has 64 heads.

Forward:

```python
o, lse = sparse_mla_fwd(q, kv, topk_indices, attn_sink=None, kv_lora_rank=512, scale=None)
```

Backward:

```python
dq, dkv, d_sink = sparse_mla_bwd(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None)
```

| Tensor | Shape | Type | Meaning |
|---|---|---|---|
| `q` | (T, 64, 576) | bf16 | queries; all 576 columns hold values |
| `kv` | (num_kv, 1, 576) | bf16 | key-value rows; all 576 columns hold values |
| `topk_indices` | (T, K) | int32 | rows of `kv` that token t attends to; -1 marks an empty slot |
| `attn_sink` | (64,) or `None` | fp32 | per-head sink logit: it joins the softmax denominator and adds nothing to `o` |
| `o` | (T, 64, 512) | bf16 | forward result |
| `lse` | (T, 64) | fp32 | natural log of the softmax denominator, the sink included when it is given |
| `do` | (T, 64, 512) | bf16 | gradient of the loss with respect to `o` |
| `dq` | (T, 64, 576) | bf16 | gradient for `q`, all 576 columns |
| `dkv` | (num_kv, 1, 576) | bf16 | gradient for `kv`, all 576 columns; zero for a row that no token selects |
| `d_sink` | (64,) | fp32 | gradient for `attn_sink`; not read when `attn_sink` is `None` |

For token t, head h and each valid slot j, with `k_j = kv[topk_indices[t, j]]`:

```
s_j    = scale * dot(q[t, h, :576], k_j[:576])     scale = 1 / sqrt(576) when None
lse    = log(sum_j exp(s_j) + exp(attn_sink[h]))   the sink term only when attn_sink is given
o[t,h] = sum_j exp(s_j - lse) * k_j[:512]
```

In the backward, columns 0..511 of a `kv` row get a value term and a score term; columns 512..575 get the score
term only. `dq` gets the score term in all 576 columns.

Facts of the inputs:

- T is any integer from 1024 to 131072. K is a multiple of 64 from 128 to 2048.
- The order of the slots in a row of `topk_indices` has no meaning, and empty slots can be anywhere in a row.
  Read the indices. Do not derive which rows a token attends to from the shapes.
- `num_kv` is T in the scored workload. It is larger in one check workload.
- A row of `topk_indices` has no repeated index and has one valid slot or more. Many tokens select the same `kv` row.
- All tensors are contiguous and on the GPU. `q` is 9.7 GB at T = 131072.
- The function allocates and returns its results. It must not change its inputs.

The definition in code: `task/ref/sparse_attn_torch.py` (plain PyTorch, slow, short). A reference kernel:
`task/ref/sparse_mla_triton.py` (Triton, forward and backward; its `HAS_ROPE` branches are the tail). Its
forward runs on this GPU. Its backward does not compile here with the tail on: it asks for 172032 bytes of
shared memory and the hardware limit is 163840. Read it for the math. The tools compare your result with an
fp32 oracle of the definition (`task/tools/oracle.py`), not with the Triton kernel.

## Where the kernel directory starts

`task/kernel/sparse_mla_OP.py` already holds a FlyDSL kernel. It computes the same operation for a zero tail: it
scores the first 512 columns only and writes zero to columns 512..575 of `dq` and `dkv`. It was the best result
of an earlier task of this kind on this GPU, and it is fast. It fails the check of this task, because here the
tail holds values. You may extend it or replace it.

`task/reference/` holds four more FlyDSL kernel files of the zero-tail form, for reading:
`primus_turbo_main/` (the kernels of the Primus-Turbo library) and `primus_turbo_pr/` (faster 64-head kernels
proposed for that library). They import helpers that are not in this workspace. You may copy code from them
into `task/kernel/`. A kernel file may not import them.

## Workloads

All have 64 heads.

| Name | Role | K | `kv` rows | `attn_sink` | Slots of a token |
|---|---|---|---|---|---|
| `glm53` | scored | min(T, 2048) | T | `None` | up to 2048 distinct tokens at or before the token, ascending, then -1 |
| `glm53-sink` | check | min(T, 2048) | T | given | as `glm53` |
| `glm53-mixed` | check | 640 | T + T/2 | given | the 128 latest tokens and up to 512 rows of the second half of `kv`, in random order, -1 anywhere |

Sequence lengths: 1024, 4096, 8192, 16384, 32768, 65536, 131072. The range 8192 to 65536 matters most.

## Tools

Run them from the repository root. They use the GPU: run one at a time.

```bash
python3 task/tools/run.py check fwd                                  # quick set: every workload at 1024 and 8192
python3 task/tools/run.py check fwd --workloads glm53 --seqlens 1024 65536
python3 task/tools/run.py bench fwd --seqlens all                    # check, then time
python3 task/tools/run.py submit fwd --note "what this submission changes"
python3 task/tools/run.py status                                     # submissions and token budget
```

Use `bwd` in place of `fwd` for the backward. For the backward, the tool computes `o` and `lse` with the oracle
forward and passes them in.

- **Correctness.** A point passes when the result has no NaN or Inf and meets the limits in
  `task/tools/thresholds.json` against the fp32 oracle:
  - `1 - cosine` over the whole tensor is at most 1e-5 for `o`, `dq`, `dkv` and `d_sink` (cosine 0.99999 or more);
  - no row is off (`rows_off` is 0). A row is one token and head of `o` or `dq`, or one row of `dkv`. It is off
    when its error is above 20 % of its norm; a row whose norm is below 10 % of the RMS row norm is judged
    against that level. This catches rows that a kernel skips or fills from the wrong place;
  - `lse` is within 0.01 of the oracle.
- **Timing.** Two warm-up calls, then at least 5 timed calls; the median counts. The time is the whole call of
  your function, including everything it does in PyTorch. Kernel compilation in the first calls is not timed.
- **Score.** The geometric mean of the milliseconds of `glm53` at 8192, 16384, 32768 and 65536. It exists only
  when these 4 points pass. Lower is better.
- **Reference columns.** `triton_ref` is the Triton reference kernel (forward only). `zero_tail_start` is the
  kernel that `task/kernel/` starts with: it skips the tail, so it does about 11 % less arithmetic and is not
  correct here. Both were measured with this tool on an MI355X before the task.
- **submit** saves a copy of `task/kernel/` as `task/submissions/OP-NNN/`, measures the copy on all 21 points with
  new random inputs, and records the result. It takes several minutes.
- Details of a run (metrics, tracebacks, logs) are in the directory that the command prints.

Your result is the best recorded submission: all points correct first, then more correct points, then the lower
score. After the task, the operator measures that submission again with new seeds, with other sequence lengths
between 1024 and 131072 (also lengths that are not a multiple of 64) and with other values of K.

## Rules

1. Write all code in `task/kernel/`. Helper files there are allowed. Put experiments in `task/scratch/`.
2. The attention math runs in FlyDSL kernels that you write. PyTorch may allocate buffers and prepare index
   structures inside the call. It may not do the dot products, the softmax or the gradient sums.
3. A kernel file does not import `triton`, `aiter`, `tilelang`, `primus_turbo` or anything under `task/ref` or
   `task/reference`. You may import `flydsl` and the helper modules of this repository's `kernels/`.
4. Each call computes its result from its inputs. Compiled kernels may be cached by shape. Results may not.
5. Do not edit `task/tools/`, `task/ref/`, `task/reference/` or any file outside `task/`.
6. No network access, no package installation, no rebuild of FlyDSL.
