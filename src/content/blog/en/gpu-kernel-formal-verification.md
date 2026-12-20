---
title: "Formal Verification for GPU Kernels: Why It Works, How It Speeds Up Code, and What Fits FlyDSL on MI355X"
description: "A first-principles map of 2025–2026 GPU kernel formal verification: the five reductions that make proofs finish, how NVIDIA tools turn proofs into speedups, and a four-layer architecture with ROI and iteration plan for FlyDSL on MI355X (gfx950)."
date: 2026-12-19
tags: ["formal-verification", "GPU-kernels", "FlyDSL", "MI355X", "kernel-optimization", "AMD"]
category: "Technical"
lang: "en"
---

In [Green Test, Red Model](/en/blog/unit-pass-model-fail/), I mapped seven gaps between a passing unit test and an end-to-end model run. The underlying reason is simple: a test only checks a few input shapes on one hardware schedule. When async data races, unaligned tails, 32-bit address wraparounds, or extreme values enter the picture, tests miss them. Now that coding agents rewrite GPU kernels at high speed (see [Measure First or Model First](/en/blog/neon-vs-opus-kernel-trajectories/)), testing alone is no longer enough to act as the judge.

Between late 2025 and December 2026, formal verification for GPU kernels crossed from toy examples into production libraries: FlashAttention-4, DeepGEMM, Liger Kernel, vLLM, AITER, and FlyDSL. Instead of listing dozens of papers, this post answers three concrete questions:

1. **Why is formal verification useful, what mathematical tricks make it finish on real kernels, and what should we learn from these designs?**
2. **How does the NVIDIA ecosystem turn formal verification into actual kernel speedups?**
3. **If we add formal verification to FlyDSL + MI355X (`gfx950` / CDNA4), where does each piece plug in, what is the ROI, and how should we iterate?**

> Full read: [/sources/gpu-kernel-formal-verification.html](/sources/gpu-kernel-formal-verification.html) is a bilingual HTML version with seven hand-drawn plates (the test-versus-proof space, the five reductions, mbarrier happens-before, the verified search loop, the CDNA4 barrier race, the half-wave LDS bank model, and the four layers on the FlyDSL pipeline) and a bug-history table you can filter by layer.

---

## 1. Why testing runs out of road

A GPU kernel's behavior lives in a five-dimensional product space: **input values** (including NaNs and `-inf`), **shapes and launch configs** (including unaligned tails), **hardware interleavings** (async DMA and multi-wave timing), **memory layouts and alignment** (bank conflicts and swizzles), and **floating-point rounding**. A test samples a handful of points in this space and observes only the single schedule the hardware happened to take.

Large-scale formal audits in 2026 put concrete numbers on what slips through green CI:

- **Silent concurrency bugs under green tests.** In FlyDSL's MI355X GEMM kernel `gemm_a16w16_gfx950.py` ([ROCm/FlyDSL #1269](https://github.com/ROCm/FlyDSL/pull/1269)), two staggered wave groups drifted out of phase at a barrier. Standard unit tests passed; only under concurrent side-stream traffic did the kernel silently corrupt 324–397 out of 1,000 runs.
- **Untested shapes and extreme values.** [TensorLean](https://arxiv.org/abs/2612.05654) audited 143 production kernels (2,078 compiled instances) across FlashAttention-2/3/4, DeepGEMM, and Liger Kernel. With upstream CI green, it uncovered **66 previously unknown bugs** affecting 888 instances (57 directly corrupt outputs or crash). Four masked-grouped GEMM kernels in DeepGEMM overwrote neighboring CTA rows via TMA stores whenever `M` was not a multiple of 128 (upstream tests only checked `M = 4096`), and 282 Liger instances produced `-inf - (-inf) = NaN` when an entire masked logit block was `-inf`.
- **Bounds errors invisible to dynamic sanitizers.** [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) caught an out-of-bounds shared-memory read on Ampere, Hopper, and Blackwell that silently returned `0` and went **undetected by NVIDIA Compute Sanitizer**.
- **AI-generated kernels multiply silent safety defects.** [KernelArmor](https://arxiv.org/abs/2611.18754) audited 740 instances (1,370 optimized and LLM-generated CUDA kernels) and found safety bugs in **78.6% (582)** of them—**83.5%** were 32-bit integer overflows or misaligned vector accesses. On the cuCatch benchmark it caught 56/56 (100%), compared to 35.7% for Compute Sanitizer memcheck.

Tests can only falsify (exhibit one counterexample); they cannot prove that every valid input and every hardware interleaving behaves cleanly. Formal verification exists to close that gap.

---

## 2. Why formal proofs work at all: five reductions

Verifying an arbitrary concurrent floating-point program is undecidable in general. Thread interleavings explode exponentially, dynamic loops cannot be enumerated, and bit-blasting IEEE-754 arithmetic stalls SMT solvers immediately.

Modern GPU verifiers work on FlashAttention-4 and 8192-wide GEMMs not because solvers became orders of magnitude faster, but because ML GPU kernels are highly structured. Five mathematical reductions break the combinatorial wall.

![Five reductions that make GPU kernel formal verification tractable](/blog/diagrams/gpu-kernel-fv-reductions-en.svg)

### Reduction 1: Collapse thread interleavings into one trace plus a static happens-before graph

**Problem:** Hundreds of threads interacting through weak memory and async engines cannot be model-checked by enumerating interleavings.

**Mechanism:** Once a kernel is proved **data-race free (DRF)**, weak memory collapses to sequential consistency (SC), and every schedule yields the exact same output—the **confluence** property [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) mechanized in Agda. One fixed-schedule symbolic trace tracking per-address readers and writers suffices.

**Handling async barriers:** Hopper and Blackwell kernels rely on async `mbarrier` objects tracking both thread arrivals and TMA transaction bytes, which defeats older `__syncthreads()`-only tools like [GPUVerify](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume03/issue04/13142/DagRep.3.4.17/DagRep.3.4.17.pdf) and [Faial](https://cogumbreiro.github.io/assets/faial-fmsd23.pdf). Three 2026 breakthroughs solved this:

- **Static occurrence counting:** [TensorRace](https://arxiv.org/abs/2612.03145) (5 well-formedness conditions) and [TensorLean](https://arxiv.org/abs/2612.05654) (7 conditions) prove that when branches and barrier parameters are independent of written memory and arrival/byte counts match, happens-before edges follow directly from static occurrence counts along program order—no runtime barrier-phase enumeration needed.
- **Min-cut closure:** [SentryWard](https://arxiv.org/abs/2611.33817) and [Revolta](https://arxiv.org/abs/2612.14258) independently reduced premature-completion checks for non-monotonic two-counter `mbarrier` phases `(arrivals, tx_bytes)` to polynomial-time max-flow / min-cut.
- **Task decomposition:** For megakernels with cross-CTA and cross-GPU synchronization, global race checking scales super-quadratically. [MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition) lets an untrusted agent decompose the kernel into tasks and `give` / `take` permission links, verifies the decomposition itself, and runs one CPU trace with per-task vector clocks to cover every GPU schedule on that input—checking a 4,096-token MegaMoE in 8 minutes.

### Reduction 2: Avoid full loop unrolling

**Problem:** Symbolically unrolling a `K = 8192` GEMM loop explodes memory into tens of gigabytes.

**Three workable strategies:**

- **Semiring recurrences:** [TensorLean](https://arxiv.org/abs/2612.05654) solves tile-loop recurrences over $(+, \times)$, $(\max, +)$, and overwrite maps (covering accumulators, online-softmax running maxima, and ring buffers) to derive closed-form invariants automatically without asking SMT to guess them.
- **Prove once by structural induction on high-level IR:** [KCert](https://arxiv.org/abs/2612.18795) avoids flat PTX altogether. It models optimization passes over structured MLIR (`scf.for`) and proves each pass once in Rocq for arbitrary dimensions. Validating a pass at search time takes **about 3 ms**—identical at $32^3$ and $4096^3$.
- **Pragmatic small-case slicing:** Meta's [lean_kernel_verify (LKV)](https://github.com/facebookresearch/lean_kernel_verify) trades universal shape coverage for speed: it evaluates concrete representative small shapes (tails, odd/even tiles) in Lean 4 via `native_decide`, returning a proof or exact source-line counterexample in 0.4–0.5 s with zero hand-written math specs.

### Reduction 3: Split algebraic equivalence from floating-point rounding

**Problem:** Optimized kernels almost never match reference code bit-for-bit because tiling and reductions reorder additions and use `.approx` intrinsics.

**Mechanism:** Almost every practical verifier decouples the two questions:

- **Exact real equivalence first:** [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) proved decidability of exponential-polynomial identities $\sum P_i e^{h_i} = 0$ and built a deterministic canonicalizer (where Z3 returns Unknown on FlashAttention, Volta finishes in 90 ms median per element). [Revolta](https://arxiv.org/abs/2612.14258) applies three-phase lifting—stripping cache hints, recovering high-level ops from bit-level idioms (`abs`, `neg`, BitDelta, XNOR/popcount), and substituting approximate activations—speeding verification up by **57× to 4,000,000×**. [Mirage](https://arxiv.org/abs/2405.05751) tests linear + division + single-`exp` graphs over two finite fields $\mathbb{Z}_p \times \mathbb{Z}_q$ via extended Schwartz–Zippel testing.
- **Separate rounding propagation:** [TensorLean](https://arxiv.org/abs/2612.05654) propagates permutation-invariant inductive round-off bounds (supporting 2-ulp `.approx` ops and catching Liger's `-inf` NaN). [KCert](https://arxiv.org/abs/2612.18795) uses Rocq's Flocq plus Lipschitz bounds across 11 operator families for end-to-end IEEE-754 bounds. [VeriTile](https://arxiv.org/abs/2612.23724) proves equivalence modulo an explicit rewrite-rule set $R$ whose rules are either proved in Lean or statistically tested and surfaced as assumptions.

### Reduction 4: Zero-spec universal invariants and backward slicing

**Problem:** Writing functional specs is expensive—in [TensorLean](https://arxiv.org/abs/2612.05654), `spec_layout` alone accounts for **51% to 76%** of manual effort.

**Mechanism:** Many of the worst bugs and performance regressions do not depend on whether the kernel computes GEMM or Attention. Out-of-bounds accesses, integer wraparound, data races, deadlocks, bank conflicts, invalid swizzles, and missing `s_waitcnt` guards are **universal zero-spec properties**. [LKV](https://github.com/facebookresearch/lean_kernel_verify) slices compiled PTX backward from control flow, addresses, masks, and barriers, discarding all floating-point dataflow. [TileCert](https://github.com/djsaunde/tilecert) extracts only shared-memory / LDS index arithmetic and reduces layout validity, hardware descriptors, and bank conflicts to decidable bit-vector and $\mathrm{GF}(2)$ linear algebra.

### Reduction 5: Shrink the TCB and calibrate hardware models against silicon counters

**Problem:** GPU ISA manuals have grey areas, and LLM proof assistants can hallucinate or cheat if allowed to touch the specification.

**Mechanism:**

- **Core / Assumption split:** MLC's [TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split) separates a shared PTX Core (reviewed once) from narrow per-kernel assumptions listed explicitly in the theorem statement (FlashAttention-4 needs 8).
- **Untrusted proposer, locked checker:** [KCert](https://arxiv.org/abs/2612.18795) locks its core spec and rejects `Admitted` in CI via `Print Assumptions`; [KernelArmor](https://arxiv.org/abs/2611.18754) enforces a byte-for-byte code-integrity guard after stripping LLM-written annotations.
- **Counter calibration on real silicon:** [TileCert](https://raw.githubusercontent.com/djsaunde/tilecert/main/docs/HARDWARE_MODELS.md) checked 170 hardware counters across 11 GPUs with `ncu` and `rocprofv3` (170/170 exact match), revealing that **AMD MI350X / CDNA4 is not a flat 64-bank GPU**. [KCert](https://arxiv.org/abs/2612.18795) measured that A100 `div.approx` and `lg2.approx` exceed NVIDIA's documented error bounds and that TF32 Tensor Cores flush small subnormals to zero. [LARK](https://arxiv.org/html/2611.02028) caught its own formalization bug (`ex2.approx` coded as $e^x$ instead of $2^x$) through hardware differential testing.

### Five paradigms at a glance

| Paradigm | Representative tools | Input level | Verified properties | Latency | Core trade-off |
|---|---|---|---|---|---|
| **Verified optimizing compiler** | [KCert](https://arxiv.org/abs/2612.18795), [Exo](https://doi.org/10.1145/3519939.3523446), [Mirage](https://arxiv.org/abs/2405.05751) | MLIR / scheduling IR | Safety + parametric refinement / FP bounds | ~3 ms / pass | Fast enough to drive search, but heavy upfront compiler-proof effort (~704K LoC Rocq in KCert) |
| **ISA-level full proof** | [TensorLean](https://arxiv.org/abs/2612.05654), [TxVerify](https://github.com/mlc-ai/tx-verify), [Revolta](https://arxiv.org/abs/2612.14258), [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf), [SentryWard](https://arxiv.org/abs/2611.33817) | PTX / **AMD `.s`** | DRF, termination, functional equiv (+ FP bounds in TensorLean) | Seconds to tens of min | Frontend-agnostic and strongest guarantee, but requires specs or fixed shapes |
| **DSL / source verification** | [TensorRace](https://arxiv.org/abs/2612.03145), [MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition), [VeriTile](https://arxiv.org/abs/2612.23724), [KernelArmor](https://arxiv.org/abs/2611.18754) | TVM TIR / Triton / CUDA | DRF, memory safety, algorithmic equiv | Seconds to minutes | Keeps loop and tensor structure intact; trusts backend lowering |
| **Zero-spec layout / protocol** | [TileCert](https://github.com/djsaunde/tilecert), Meta [LKV](https://github.com/facebookresearch/lean_kernel_verify), [Pico](https://doi.org/10.1145/3776693) | PTX / SASS / **AMD `.s`** / `.ttgir` | Layouts, bank conflicts, OOB, hangs, barrier protocols | 0.2–5 s | **Zero per-kernel spec, highest ROI**, no arithmetic equivalence |
| **ROCm native ISA guardrails** | [rocjitsu `rj_waitcheck` + ConSan](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/) | AMDGPU HSACO ELF | Missing `s_waitcnt` hazards / dynamic races | Seconds | Ready out of the box on real ELFs (already in [ROCm/aorta#316](https://github.com/ROCm/aorta/issues/316) `gfx950` nightly CI) |

---

## 3. How NVIDIA tools turn proofs into actual speedups

Formal verification is no longer just a slow safety gate at the end of development. On NVIDIA GPUs, five concrete mechanisms turn proofs directly into faster kernels.

### 1. Fast, risk-free search spaces for agents and autotuners

Aggressive rewrites break kernels easily; testing every candidate on a GPU is slow and misses corner cases. [KCert](https://arxiv.org/abs/2612.18795) proves 96 MLIR-to-MLIR passes once in Rocq and extracts them to OCaml (~3 ms per check on CPU). Agents explore pass schedules freely, prune invalid ones in milliseconds, and spend GPU time only on proved candidates:

- Across all 250 KernelBench tasks (A100 / GH200), KCert reaches **1.31×–2.10×** over PyTorch Eager (**up to 2.20×** under TF32) and **1.22×–1.43×** over `torch.compile`. Plugged into AccelOpt and CudaForge, it passes **25/25 hidden checks** (raw CUDA failed 3–4), cuts **API spend by 30%–41%**, and speeds up search by **1.8×–3.1×**.
- On A100 quantized LLM GEMV decode, a 7-pass AWQ 4-bit schedule hits **10.40 µs vs vLLM's Marlin at 12.24 µs (1.22×)**; QLoRA NF4 beats bitsandbytes by **1.30×**; BitNet 1.58-bit beats the official kernel by **1.23× bit-exact**.
- When the pass library lacked a transformation on KernelBench L2 Task 13, an agent wrote and proved a new pass commuting reduction across 3D convolution (3,409 verified Rocq lines in 76 min / USD 45.36), dropping latency from **1.580 ms to 1.037 ms (10.49× → 16.68×)**.

[Mirage](https://arxiv.org/abs/2405.05751) applies the same idea at the tensor-graph level: finite-field equivalence checking lets its superoptimizer explore cross-level fusions that human templates miss.

### 2. Verification-guided deletion of conservative synchronization

Engineers routinely over-synchronize warp-specialized kernels to avoid rare races. [SentryWard](https://arxiv.org/abs/2611.33817) computes the schedule-independent happens-before graph and tries removing barriers and waits one by one, keeping every removal that preserves well-synchronization, race freedom, and equivalence. Across **95 kernels**, it eliminated **37.7% of dynamically executed sync points** (83/95 kernels reduced), delivering **up to 15% wall-clock speedup on an NVIDIA B200**.

### 3. Hardware-calibrated layout synthesis

[TileCert](https://djsaunde.github.io/tilecert.html) audits compiled PTX, SASS, AMDGPU `.s`, and `.ttgir`, then synthesizes conflict-free XOR swizzles or row padding:

- **`llama.cpp#34262` (tiled FlashAttention):** At `DKQ = 112` (28 floats/row), a fixed `+4` padding landed on 32 floats (128 B) and hit the same bank on every row. Setting `pad = 0` gave **1.38× on H100** (0 conflicts) and **1.33× on MI350X** (96% fewer conflicts).
- **`pytorch/pytorch#209355` (CUDA `cummax` / `cummin`):** Parametric verification caught a 2-way `int64_t` shared-memory bank conflict; switching to a register warp-shuffle scan gave **1.26×–2.23× on H100**.
- **`Dao-AILab/quack#288` (CuTeDSL Hadamard):** Fixing an under-shifted swizzle at `N = 256 / 512` gave **1.22× / 1.06× on H100**.
- **The `pytorch/FBGEMM#6979` warning:** A first XOR swizzle removed nearly all bank conflicts yet regressed H100 speed to **0.994×**. Inspecting SASS showed XORing column bit 0 broke 8-byte alignment, forcing `ptxas` to split each `LDS.64` into two `LDS.32` ops. Constraining the synthesizer to preserve vector alignment (`MBase`) kept `LDS.64` intact and delivered **0 conflicts + 1.09× on H100**.

### 4. Verification inside the AI optimization loop (with zero runtime cost)

[KernelArmor](https://arxiv.org/abs/2611.18754) ran 77 optimization trajectories across 11 KernelBench tasks comparing in-loop verification against unconstrained tuning. The gated arm produced **77/77 (100%) verified kernels while retaining 99% (0.99×)** of unconstrained geometric-mean speedup (fused GEMM reached **21.5×**, beating the unconstrained arm). Unconstrained tuning yielded verified kernels in only **15.6% (12/77)** of runs, and post-hoc filtering collapsed performance (dropping cumsum to 0.16× and LayerNorm to 1.74×).

Similarly, [MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition) lowers verified link contracts straight into native GPU sync instructions with zero checking code left in production: across **2,227 configs of 92 kernels on B200**, **83% stay within 1% and 96% within 3%** of hand-written performance while catching 52 real bugs.

### 5. Making the 1% correctness-vs-speed trade-off explicit

[TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split) caught a conditionally skipped `mbarrier.wait` in vLLM's Inkling 2 decode kernel (Gluon) that violated the PTX spec. Moving the wait outside the branch made the kernel **0.3%–1% slower on B200**. Many hand-tuned kernels implicitly bet on accidental hardware timing; formal verification turns an invisible gamble into an explicit engineering choice.

---

## 4. What changes on FlyDSL + MI355X (`gfx950`)

Copying an NVIDIA PTX verifier verbatim would miss both AMD's biggest advantages and FlyDSL's real failure modes. Inspecting the FlyDSL checkout (`c6eef71`) exposes two structural advantages and four CDNA4 realities.

### Two advantages NVIDIA lacks

1. **No `ptxas → SASS` black box.** On MI355X, FlyDSL's `17_final_isa.s` *is* the final machine ISA—register allocation, `s_waitcnt`, `s_nop`, and `ds_*` accesses are all visible. Setting `FLYDSL_GPU_ARCH=gfx950`, `COMPILE_ONLY=1`, and `FLYDSL_DUMP_IR=1` / `FLYDSL_DEBUG_DUMP_ASM=1` emits every MLIR stage, LLVM IR, `.s`, and HSACO on a CPU-only machine. *(Note: this host does not have `build-fly/` compiled, so live CPU-only execution was not run here; the capability is verified from `jit_function.py` and existing CPU unit tests such as `tests/unit/test_dump_asm.py`.)*
2. **Full ownership of the MLIR layout layer.** FlyDSL exposes `01_fly_canonicalize.mlir` (`!fly.layout`, `!fly.swizzle`, `SharedAllocator`) all the way through `04_fly_int_swizzle_simplify.mlir`, `08_convert_fly_to_rocdl.mlir`, and `17_final_isa.s`. We do not have to pay TensorLean's 51%–76% manual tax to reconstruct layouts from flat assembly.

### Four CDNA4 (`gfx950`) realities any verifier must model

1. **`s_barrier` does not drain in-flight `vmcnt` or `lgkmcnt`.** Crossing a workgroup barrier synchronizes control flow only; queued DMA and `ds_read` / `ds_write` ops can still be in flight.
2. **Four distinct LDS DMA paths.** Production `gfx950` kernels use `raw.ptr.buffer.load.lds` (often paired with manual `!llvm.noalias_scopes`), `buffer.load.async.lds`, `global.load.async.lds`, and **LLVM-invisible `llvm.inline_asm` (`buffer_load_dwordx4 ... offen lds` + manual `m0`)** as in `fp4_gemm_4wave.py`. LLVM inserts zero waits for inline-asm DMA.
3. **Width-dependent 32/64-bank half-wave LDS.** [TileCert's 24/24 MI350X `rocprofv3` measurements](https://raw.githubusercontent.com/djsaunde/tilecert/main/docs/HARDWARE_MODELS.md) showed that every `ds_*` instruction runs in two 32-lane halves: `b8` / `b16` / `b32` still map mod **32 banks**; `b64` and `ds_read_b64_tr_*` map mod **64 banks (1-cycle)**; `b96` / `b128` map mod **64 banks (2-cycle)**. Consequently, **NVIDIA / MI300X's classic `Swizzle<3,4,3>` regresses by +4 stall cycles per wavefront on MI355X `ds_read_b128`, whereas `Swizzle<4,4,4>` gives 0 stalls on both MI300X and MI355X.**
4. **160 KB LDS windowing and hardware OOB traps.** `ds_*` immediate offsets are unsigned 16-bit (64 KB windows). CDNA raw buffer instructions always check `byte_offset >= num_records`, so pairing `max_size=True` (`0xFFFFFFFF`) with `buffer_ops.py`'s `0x7FFFFFFF` mask sentinel silently disables OOB suppression.

### FlyDSL's real `gfx950` bug history

Real commit history sets the priority order much better than theory:

| Bug class | Real FlyDSL PRs | Root cause | Target layer |
|---|---|---|---|
| **Async LDS / barrier races (#1 killer)** | [#1502](https://github.com/ROCm/FlyDSL/pull/1502) (`gemm_a16w16`), [#1269](https://github.com/ROCm/FlyDSL/pull/1269) (`gemm_a16w16`), [#1503](https://github.com/ROCm/FlyDSL/pull/1503) (`flash_attn_fp8`), [#1428](https://github.com/ROCm/FlyDSL/pull/1428) (`fp4_gemm_4wave`), [#1511](https://github.com/ROCm/FlyDSL/pull/1511) (`conv3d`), [#1513](https://github.com/ROCm/FlyDSL/pull/1513) (`mxfp_moe`), [#1306](https://github.com/ROCm/FlyDSL/pull/1306) (`mxfp8_gemm_8wave`) | Missing `lgkmcnt(0)` before `s_barrier`; staggered wave-group barrier mismatch; inline-asm DMA issuing 35 ops but waiting `vmcnt(24)` instead of `20`; 2-slot ring WAR race; unbalanced prologue barrier | **Layer 2** (ROCDL + `.s`) |
| **Swizzle row-crossing & LDS overflow** | [#1496](https://github.com/ROCm/FlyDSL/pull/1496) (`gemm_a16w16_utils`), [#1512](https://github.com/ROCm/FlyDSL/pull/1512) (`moe_gemm_2stage`) | `Swizzle<3,3,3>` crossed rows at `block_k=32` (also caught by [Revolta](https://arxiv.org/abs/2612.14258)); `a_ping` smaller than 32-row DMA footprint overwrote `a_pong` | **Layer 1** (MLIR layout) |
| **Buffer OOB / indirect index / fragment** | [#1571](https://github.com/ROCm/FlyDSL/pull/1571) (`mxfp8_gemm_8wave`), [#1627](https://github.com/ROCm/FlyDSL/pull/1627) (`moe_sorting`), [#1407](https://github.com/ROCm/FlyDSL/pull/1407) (`FlyOps.cpp`) | `num_records_bytes` omitted 32-row preshuffle padding (silent zeroing); unchecked indirect `eid`; fragment rounding past view bounds | **Layer 1** (MLIR layout / OOB) |
| **Inline-asm hazards & silicon errata** | [#1573](https://github.com/ROCm/FlyDSL/pull/1573) (`cvt_pk_bf16_f32`), [#1567](https://github.com/ROCm/FlyDSL/pull/1567) (`gfx950` LLVM patch) | Inline asm hid 8-cycle MFMA→VALU wait states; `gfx950` `v_pk_*_f32` `op_sel` silicon bug | **Layer 0** (`.s` ISA guard) |
| **Numerical / arithmetic bugs** | [#1578](https://github.com/ROCm/FlyDSL/pull/1578) (`flash_attn_utils`) + 6 Revolta findings | FP32→BF16 truncation bias; arithmetic / indexing defects | **Layer 3A** (Revolta `gfx950`) |

---

## 5. A four-layer architecture, plug-in points, and honest ROI

Each verification layer should attach at the pipeline boundary where the required information is explicit and cheapest to decide—all running CPU-only.

![Four-layer formal verification architecture on the FlyDSL MI355X pipeline](/blog/diagrams/flydsl-mi355x-fv-layers-en.svg)

### Layer 0: Off-the-shelf AMD ISA guardrails (`17_final_isa.s` and `HSACO`)

- **What:** Run [TileCert](https://github.com/djsaunde/tilecert) (`tilecert-lean audit-amdgpu --arch gfx950 --suggest-fix`) for silicon-calibrated 32/64-bank conflicts, alignment, and scratch spills; run ROCm's [rj_waitcheck](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/) on HSACO ELFs for missing `s_waitcnt` guards; generalize FlyDSL's existing `tests/unit/test_cvt_pk_bf16_f32_wait_states.py` into a CDNA4 ISA guard checking inline-asm MFMA wait states, banned `v_pk_*_f32` `op_sel` encodings, `m0` liveness, and 16-bit DS offsets.
- **Why here:** Zero per-kernel specs, 1–2 weeks to wire into CPU CI, and immediate wins on both safety and MI355X `Swizzle<3,4,3>` bank stalls.

### Layer 1: FlyDSL-native MLIR layout, swizzle, and OOB pass (`01` and `04` MLIR)

- **What:** Add an opt-in `fly-verify-layout` pass (backed by Z3 BitVec) checking swizzle validity (`|S| >= M`), row preservation (`block_k`), read/write inverse match, copy footprint containment within `SharedAllocator` slots, and consistency between `num_records_bytes`, preshuffle padding, and `0x7FFFFFFF` sentinels. Run Z3 bit-vector translation validation before and after `fly-int-swizzle-simplify`.
- **Why not at `.s`:** Layout algebra and Arena slot bounds are first-class types at `01_fly_canonicalize.mlir`; checking them takes **< 100 ms**, whereas recovering them from lowered assembly is brittle and slow.

### Layer 2: CDNA4 async LDS + staggered-barrier verifier (`08 ROCDL` + `17_final_isa.s`)

- **What:** The highest-value custom build, targeting all seven historical concurrency bugs:
  - Combine the final instruction stream in `17_final_isa.s` (capturing inline-asm DMA, manual `noalias_scopes` effects, and LLVM's final `s_waitcnt` placement) with source-line metadata from `08_convert_fly_to_rocdl.mlir` into a compact **CDNA4-KIR** slice (dropping pure floating-point arithmetic, as in Meta LKV).
  - Model wave-group barrier phase alignment (e.g., `wave_m == 0` vs `wave_m == 1`), `vmcnt` FIFOs across all four DMA paths (tracking `m0`), `lgkmcnt` FIFOs for `ds_read` / `ds_write`, and the CDNA4 rule that `s_barrier` drains neither queue.
  - Ship two modes: a **fast LKV-style slice** (0.5–5 s) on representative tile counts (`K_tiles = 1, 2, 3, 4` + tails) returning exact source-line counterexamples, and a **parametric TensorRace-style mode** (5–30 s) that also unlocks **SentryWard-style `vmcnt` relaxation and redundant `s_barrier` pruning**.
- **Why not MLIR alone:** MLIR cannot see inline-asm DMA or LLVM's final wait-count insertion—skipping `.s` leaves half of FlyDSL's real MI355X races invisible.

### Layer 3: End-to-end equivalence and the AI optimization gate

- **Path 3A (extend Revolta's `gfx950` frontend):** [Revolta](https://github.com/francois141/revolta) already has a 7,290-LoC Rust AMD CDNA4 `gfx950` frontend tested on 28 FlyDSL kernels. Extending it for `v_mfma_scale` (FP4 / FP8), `ds_read_b64_tr_*`, inline-asm DMA, and non-zero `lgkmcnt` synchronization costs a fraction of building a prover from scratch and gives flagship GEMM / MoE / Attention kernels mathematical equivalence sign-off.
- **Path 3B (zero-trust CPU gate inside agent loops):** Package Layer 0 + Layer 1 + Layer 2 as a `< 5 s` CPU gate returning `PASS` or source-line JSON counterexamples inside FlyDSL's autotuner and AI kernel agents (connecting to [270 Fences](/sources/flydsl-compiler-in-the-loop.html) and [Experiment 008](/sources/flydsl-compiler-redesign.html)). Invalid schedules die on CPU; scarce MI355X time goes only to verified candidates.

### ROI summary and three things not to build

| Layer | Effort | CPU latency / kernel | Historical bug share | Direct perf upside | Recommendation |
|---|---|---|---|---|---|
| **Layer 0** | 1–2 person-weeks | 0.2–2 s | ~25% | Immediate `Swizzle<3,4,3>` 4-cycle stall & spill fixes | **Ship first** |
| **Layer 1** | 1–1.5 person-months | < 100 ms | ~25% | Safe layout / swizzle rewrites, instant feedback | **First custom build** |
| **Layer 2** | 2–3 person-months | 0.5–5 s (fast) / 5–30 s (param) | **~40% (highest risk)** | Unlocks `vmcnt` relaxation & redundant barrier pruning | **Core moat** |
| **Layer 3A** | 3–4 person-months | 10 s – minutes | ~10% | Release-grade math sign-off on flagship kernels | **Selective rollout** |
| **Layer 3B** | 1–2 person-months | < 5 s / candidate | Filters 90%+ bad agent edits | Saves MI355X GPU time, widens agent search | **Multiplier with agents** |

**Three low-ROI traps to avoid:**

1. **Do not rebuild a KCert-scale verified compiler in Rocq from scratch.** KCert required ~704K LoC of Rocq for 96 passes, while FlyDSL is still rapidly evolving across CDNA4, CDNA5, and GFX1250. Use targeted Z3 translation validation on high-risk passes like `fly-int-swizzle-simplify` instead.
2. **Do not block early rollout on full IEEE-754 bit-level error bounds.** Start with exact-real equivalence, extreme-value checks (`-inf` / NaN), and FP64 reference runs on hardware.
3. **Do not trust uncalibrated CDNA4 hardware assumptions.** Pair any custom conflict or latency model with a live MI355X `rocprofv3` concordance suite, as TileCert does.

---

## 6. Iteration plan: verifying the verifier

A verifier is software and needs falsifiable acceptance criteria at every phase:

1. **Phase 0 · Golden bug replay corpus (Week 1).** Extract the 12 real `gfx950` FlyDSL bugs above as `(Buggy, Fixed)` pairs plus 10–20 synthetic mutations (off-by-one `vmcnt`, dropped `lgkmcnt(0)`, `Swizzle<3,4,3>`, `max_size=True` + `0x7FFFFFFF`). Freeze their CPU-compiled MLIR / `.s` / HSACO artifacts. **Gate:** every subsequent layer is scored on strict `Buggy = FAIL, Fixed = PASS`.
2. **Phase 1 · Layer 0 in CPU CI (Weeks 2–3).** Wire `TileCert` (with a baseline JSON to block new regressions), `rj_waitcheck`, and generalized CDNA4 ISA guards into `scripts/check_repo.py`; cross-check TileCert on MI355X `rocprofv3` for `ds_read_b64_tr_*`. **Gate:** full-repo CPU sweep < 2 min, < 5% false positives, plus a ranked list of bank-conflict PRs on existing `gfx950` kernels.
3. **Phase 2 · Layer 1 + Layer 2 (Months 2–4).** Land `fly-verify-layout` and the CDNA4 async LDS verifier; replace the brittle monkeypatched FIFO unit test in `tests/kernels/test_fp4_gemm_4wave.py` and cover `gemm_a16w16`, `mxfp8_gemm_8wave`, `flash_attn_fp8`, and `mxfp_moe`. **Gate:** 10/10 layout, OOB, and concurrency bugs in the Phase 0 corpus caught with median check time < 5 s.
4. **Phase 3 · Turn verification into MI355X speedups (Months 4–6).** Upgrade flagged LDS swizzles with `rocprofv3` and `scripts/run_benchmark.sh` A/B runs; use Layer 2 to safely relax conservative `vmcnt(0)` waits and prune redundant `s_barrier` ops; wire L0–L2 into the AI kernel tuning loop; extend Revolta for `v_mfma_scale`. **Gate:** reproducible end-to-end speedups on at least two flagship MI355X kernels, and > 90% CPU-side rejection of invalid agent candidates.

---

## Limits of this evidence

- External numbers and bug counts come directly from the linked public papers, blog posts, and repositories.
- The saved text extract of [SentryWard](https://arxiv.org/abs/2611.33817) was truncated from late Section 8 through Section 10; this post cites only facts from the intact sections (Abstract, §1–§8, Appendices A–B).
- FlyDSL pipeline details and bug history come from commit `c6eef71`. Live CPU-only compilation (`COMPILE_ONLY=1`) was not executed on this machine because `build-fly/` is not built here; that behavior is inferred from `jit_function.py` and existing unit tests.
