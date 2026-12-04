# Sparse attention kernels for DeepSeek-V4.1 Flash and GLM-5.3 on MI355X

Source of record for **Experiment 009** (`/sources/sparse-attention-v41flash-glm53.html`).

The sparse attention training kernel (`sparse_mla_func` in [Primus-Turbo](https://github.com/AMD-AGI/Primus-Turbo))
measured on the layer shapes of the two models a performance target names, instead of the shapes of a benchmark.

**Headline:** On DeepSeek-V4.1 Flash's own layer mix (5 window-only layers, 18 with pool ratio 2, 20 with pool
ratio 1), two open PRs ([#760](https://github.com/AMD-AGI/Primus-Turbo/pull/760),
[#761](https://github.com/AMD-AGI/Primus-Turbo/pull/761)) make forward plus backward 1.17x to 1.26x faster than
`main` at 8K to 64K tokens, and 1 - cosine against fp32 stays at or below 4.3e-6 on the 38 layers with pooled rows.
Window-only layers return a wrong `dkv` in 127 rows when the index rows use the reference model's slot order
([#771](https://github.com/AMD-AGI/Primus-Turbo/issues/771)). GLM-5.3 needs a kernel that scores a 64-column RoPE
tail; Primus-Turbo had none with a backward that runs on MI355X. Two agent sessions wrote one
([#772](https://github.com/AMD-AGI/Primus-Turbo/pull/772)): the forward is 2.3x faster than the Triton forward.
No GB300 or B300 number exists in this archive.

---

## Hardware and software

| | |
|---|---|
| Node | 8x AMD Instinct MI355X, gfx950, 288 GiB HBM3E each |
| ROCm | 7.2.4 |
| Image | `rocm/sgl-dev:v0.5.22-rocm724-mi35x-20261029` (PyTorch 2.11.0+rocm7.2, Triton 3.7.0) |
| FlyDSL | 0.5.4 |
| Primus-Turbo | `main` at `95252925`; PR #760 at `e07fbcea`; PR #761 at `f6f9a488`; PR #772 at `0c39b7ee` |
| Shapes | [DeepSeek-V4.1-Flash `inference/config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json), [GLM-5.3 `config.json`](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Measured | 2026-12-04, with the node's serving job stopped and every GPU sampled idle before a run |

## Files

| File | Content |
|---|---|
| `results/v41flash-timing.csv` | Per row: forward and backward time of `main` and of the two PRs, median over 8 runs per side |
| `results/v41flash-timing-runs.csv` | Every run behind those medians (side, GPU, seed, calls per block) |
| `results/v41flash-timing-summary.json` | The summary the page's tables are built from |
| `results/v41flash-accuracy.csv` | 1 - cosine of `o`, `dq`, `dkv`, `d_sink` against the fp32 oracle for `main`, the PRs and Triton; rows of `dkv` that are off; the kernel functions each row reached |
| `results/glm53-controls.csv` | Before the sessions: the Triton kernel with its tail on (forward passes, backward does not compile) and the zero-tail starting kernels |
| `results/glm53-submissions.csv` | Every submission of the two agent sessions, with the agent's own note |
| `results/glm53-final-checks.csv` | Final correctness checks of the two result kernels: 126 points |
| `results/glm53-timing-runs.csv` | Final timing runs: new kernels, zero-tail starting kernels, Triton forward |
| `scripts/v41flash/` | Row builder (`rows.py`), fp32 oracle (`oracle.py`), accuracy and timing harness (`bench.py`), container and round scripts, summaries, and the reproduction of #771 |
| `scripts/glm53/` | The task as the agent received it (`task-README.md`, `BRIEF-*.md`), the checking tool (`run.py`, `oracle.py`, `thresholds.json`), the plain definition (`sparse_attn_torch.py`), and the final evaluation scripts |

Row names: `v41-r0-T` window only with the reference model's slot order, `v41-r0p-T` the same with the benchmark's
slot order, `v41-r2-T` and `v41-r1-T` window plus 512 picks of a pool of T/2 or T rows, `flash-cr4-T` the earlier
benchmark row (pool ratio 4), `glm53-T` up to 2048 picks with a scored tail.

## Method

- **DeepSeek-V4.1 Flash.** Both sides run through the public op with the FlyDSL backend. One process per side and
  run, one GPU each, a new container each time. 5 warm-up calls, then 9 timed blocks; the median of the blocks is
  one run. 8 runs per side on 4 GPUs, order alternated. Rows at T = 1024 were timed again with 2000 calls per block.
- **GLM-5.3.** Kernel functions called directly. 2 warm-up calls, then at least 5 timed calls; the median is one
  run. 4 runs per kernel on 2 GPUs, order alternated.
- **Oracle.** The same bf16 inputs, the definition computed in fp32 with autograd, never rounded to bf16.
- **Inputs.** Standard-normal bf16 values. Index rows follow the reference models' rules; the picks are uniform
  random among the visible rows.

## Limits

- No measurement on NVIDIA hardware.
- Single-kernel times on random inputs; one sequence per call.
- The new GLM-5.3 backward needs about 190 GiB of workspace at T = 65536 with top-k 2048, and its `dkv` does not
  repeat bit-exactly (a few elements per million differ by one bf16 unit in the last place).
- The scripts expect the directory layout of the measuring host: the container mounts in `side.sh` and
  `final-dev.sh` name a Primus-Turbo tree with its built extension and a FlyDSL build.
