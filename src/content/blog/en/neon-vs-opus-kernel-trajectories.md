---
title: "Measure first or model first: Opus 5.5 and Gemini 4 Neon on one FlyDSL kernel task"
description: "Three agent runs on the same FP8 GEMM kernel on MI355X, read request by request: both models found the same first fix and the same headroom, and they differ in when they measure, how much they rewrite, and when they keep a result."
date: 2026-12-02
tags: ["agents", "kernel-optimization", "FlyDSL", "MI355X", "GPU-kernels", "evaluation"]
category: "Technical"
lang: "en"
---

We gave one GPU kernel task to two models and read what each did, request by request. Claude Opus 5.5 sealed a small, verified gain in 38 minutes and used less than a third of the token budget. Gemini 4 Neon (model ID `gemini-4-neon`) used the whole budget twice, in two different CLIs. One run ended with a variant that failed the holdout check. The other ended with nothing sealed.

The result table reads as "Opus writes kernels better". The trajectories do not support that. Both models found the same first fix and the same headroom. They differ in when they measure, how much they rewrite at once, and when they keep a result. Part of the gap also comes from our own setup.

## The task and its rules

The kernel is the FP8 row-scale GEMM of [FlyDSL](https://github.com/ROCm/FlyDSL) v0.5.4, [`kernels/gemm/fp8_gemm_4wave.py`](https://github.com/ROCm/FlyDSL/blob/v0.5.4/kernels/gemm/fp8_gemm_4wave.py). It computes `C = (A * sa) @ (B * sb)^T` with FP8 operands, one scale per row, and bf16 output. The target is one AMD Instinct MI355X.

The agent works inside an internal kernel-development harness. The harness is not public, so I describe its rules here:

- There are two development shapes: a small one (M512 N2112 K7168) and a large one (M5120 N5120 K8320).
- A **screen** is a quick trial of the working tree. It registers nothing and is not evidence.
- A **formal measurement** saves the working tree as a named variant. It checks the output against a reference on fresh inputs and times the variant paired with the baseline. It takes a few minutes.
- To finish as `completed`, the agent must show a plateau: three different directions, each formally measured, none clearly better than its best variant.
- At the end, the harness measures the final variant once on a holdout shape (M8192 N8192 K8192). The agent must not tune on it. A regression there fails the gate.
- The token budget is 30M for the search and 3M for the wrap-up. It counts input tokens, cached or not, and output tokens. After 30M the harness refuses new measurements. After 33M a watcher stops the agent.

Two consequences follow from these rules. A result exists only after the agent formally measures it. And because every request sends the whole context again, spend is about the number of requests times the prompt size.

Each run got the same brief, the same budget, and one idle MI355X at a fixed clock. I ran each pairing once.

## Results

| | Opus 5.5 + Claude Code | Neon + Claude Code | Neon + Antigravity CLI |
|---|---|---|---|
| Outcome | completed, holdout passed | finalized, holdout failed | not sealed, stopped at the limit |
| Wall time | 38 min | 68 min | 97 min |
| Tokens used | 9.45M | 33.4M | 33.3M |
| Model requests | 64 | 108 | 153 |
| Prompt per request, median | 146K | 315K | 241K |
| Screens | 22 | 14 | 10 |
| Formally measured variants | 4 | 1 | 0 |
| First edit | 1.4 min | 6.8 min | about 9.3 min |
| First formal measurement done | 9.5 min | 37.6 min | none |
| Tokens per GPU measurement | 0.33M | 1.96M | 3.33M |
| Lines changed in `kernels/` at the end | +113 −121 | +2567 −8 | +2126 −15 |

"GPU measurement" counts screens plus formal measurements.

![Three agent runs on one time axis: prompt size, budget used, screens and formal measurements](/blog/neon-vs-opus-kernel-trajectories/timeline.png)

Grey is the prompt size of each request. The blue line is the budget used. Triangles are screens, coloured by the best configuration in that screen. Diamonds are formal measurements and stars are holdout measurements. One screen can compare several configurations: the last green triangle of the Antigravity run is a reference configuration at ×1.03, and the two Stream-K configurations beside it measured ×0.59. The Antigravity CLI stream has no timestamps, so its request positions are approximate. Screens and measurements use the harness clock.

## The same first fix and the same headroom

All three runs made the same change. FlyDSL's [`xcd_remap_pid`](https://github.com/ROCm/FlyDSL/blob/v0.5.4/kernels/gemm/fp8_gemm_utils.py#L23-L41) reorders workgroup IDs so that tiles sharing input rows run on the same XCD and share its L2. The original code turns the remap off below 1024 workgroups. On the small shape, each of the 8 XCDs then reads all of A and B. All three runs enabled the remap for every grid size. In both Claude Code runs it was the first edit. Opus's later profile shows the L2 hit rate on the small shape going from 40% to 80%.

Both models also saw the same headroom on the large shape. The original kernel uses 256×256 tiles there, and only one workgroup fits on a compute unit (CU) because each needs 128 KB of local data share (LDS). The large shape is 400 tiles on 256 CUs, so a second round runs with 144 tiles and is partly empty. Opus put the cost at 20–25% of the runtime and wrote in its report that it did not attempt it. Neon built its plan on it.

So the difference between the runs is not what the models noticed. It is what they did next.

## How Opus worked

Opus's reasoning is not readable in the transcript. This reconstruction uses its commands, their output, and 11 short messages.

| Minute | Budget used | What it did | Result |
|---|---|---|---|
| 0–1.4 | 0.40M | Read the contract, two kernel files, and the hardware counters of the baseline | L2 hit rate on the small shape: 40.3% |
| 1.4–2.6 | 0.48M | XCD remap for every grid size; then 192×192 tiles on the large shape | Small: 33.1 µs (baseline 34.3). 192×192: 243 µs, reverted |
| 3.3–7.2 | 1.52M | Read the PC samples of the baseline; made the number of LDS pipeline stages a parameter | Most samples wait at `s_waitcnt vmcnt(4)` (553) and `s_barrier` (331). 4 stages: 32.0 µs |
| 7.5–9.5 | 1.63M | Formal measurement of this variant | Small ×1.079, improved. Large ×1.004 |
| 9.6–20 | 4.9M | 11 more screens on the small shape: 5 stages, split-K in two forms, tile sizes | None clearly better. Split-K with atomic adds: 40 µs |
| 20–26 | 6.5M | Large shape: a probe that stores only a quarter of C, then a vectorized epilogue, non-temporal stores, earlier scale loads | Probe: 185.6 µs against 204. No gain from the three changes |
| 26–34.3 | 8.4M | Read the completion policy; formally measured three no-gain directions | All three: no clear change |
| 34.6–38.3 | 9.45M | Wrote the plateau evidence, checked that the working tree equals the saved variant, closed the episode | Holdout ×0.994, no clear change. Sealed as `completed` |

The pattern is constant. A measurement picks the next step: a counter, or the instruction where the PC samples wait. Each change is one parameter on the existing kernel. Opus put the edit, the screen, and an output filter into one shell command, so a result came back within a minute. It saved the first 7% gain at once. The wrong-output probe is typical. Before it worked on the epilogue, it spent one screen to learn that skipping three quarters of the output stores saves about 18 µs. That bounds what a better epilogue can win.

Its final variant changes +115 −122 lines. With two pipeline stages the schedule equals the original one, so the 256×256 path, and with it the holdout, does not move.

## How Neon worked

Neon's transcript contains summaries of its reasoning. Their tone is not reliable: one of them calls results that are two to three times slower "monumental performance gains". So I judge by actions.

| Minute | Budget used | What it did | Result |
|---|---|---|---|
| 0–5.8 | 2.16M | Read 18 files in full: contract, README, both baseline ISA dumps, four other GEMM kernel files, the completion-policy code. Computed the theoretical peak and a CU-utilization table per tile size. Planned three phases, formal evaluation last | By its estimate, the small shape runs at 5.5% of peak |
| 6.8–7.9 | 2.68M | The same XCD remap fix, and removed some barriers | Screen: small ×1.024, large ×1.014. Not saved |
| 10–22 | 8.0M | A new 2-stage kernel: runtime K loop, preshuffled B, 160×160 tiles so that two workgroups fit on a CU | Two screens with wrong output, then small ×0.989 and large ×1.055. It expected 125–135 µs and measured 198.8 µs |
| 23.7–36 | 16.2M | Split-K with atomic adds inside the new kernel | First output was 1/7 of the expected value. After fixes: ×0.33 to ×1.01 |
| 36.7–37.6 | 16.6M | Its only formal measurement: the 2-stage 160×160 variant | Small ×1.024, large ×1.038, both improved |
| 39–48 | 21.8M | B loaded straight into registers; then a rewritten 8-wave kernel | Direct B: 13–36% slower. 8-wave: large ×1.055, not saved |
| 49.5–65 | 30.7M | Stream-K with 256 persistent workgroups; then a hybrid design | ×0.47 and ×0.55. The next screen was refused: the budget was in wrap-up |
| 65.3–68.2 | 33.4M | The completion check failed for lack of plateau evidence; finalized the 160×160 variant | Holdout ×0.869, regressed. Stopped by the watcher before a report |

Its plan at 0.7 minutes says: "I'll aim to maximize performance first, then evaluate these branches from the peak variant." The run follows that sentence. Each direction is a new kernel structure, debugged until the output is correct, followed by the next larger structure. At the end the working tree had 2567 new lines under `kernels/`. The saved variant differs from the original by +791 −24 lines.

The Antigravity CLI run has the same shape, more extreme. It did not try the small fix on its own. It started with a rewrite that included the fix. In 97 minutes it ran 10 screens and no formal measurement. Its plan had a step "Evaluate v1" that stayed pending to the end. Its best screens, split-K at ×1.10 on the small shape and an 8-wave kernel at ×1.01 to ×1.03 on the large one, were never saved.

## Where they differ

| | Opus 5.5 | Neon, both runs |
|---|---|---|
| What picks the next step | A measurement: which instruction waits, how a counter moved | A model: theoretical peak, CU-utilization tables, the gap to hipBLASLt. The model was too optimistic several times |
| Size of one change | One parameter on the existing kernel | A new kernel structure per direction |
| Feedback rate | One GPU measurement per 0.33M tokens | One per 2.0M and 3.3M tokens |
| When a result is saved | At 7.5 min, after a screen showed 7% | At 37 min in one run, never in the other |
| After a failure | Revert and try the next small change | Debug until correct, then start a larger structure |
| Completion policy | Looked it up at 26 min and turned three failed attempts into plateau evidence | Read the policy code in the first 6 minutes, left it for the last step, and did not reach it |
| Context | Opened 2 files in full; inspected everything else through `grep` and `cut`. Largest prompt 219K | 34 and 58 read or search calls, whole ISA dumps included. Largest prompt 530K and 404K |

The budget follows from the last row. Opus: 64 requests at about 146K each is 9.4M. Neon in Claude Code: 108 requests at about 315K each is 34M. Neon did not run out because single steps were expensive. Each request carried twice the context, and there were 1.7 times as many.

Compaction did not change this. Neither Claude Code run compacted its context. For the Antigravity run I set compaction at 400K. It fired once, prompts became smaller, the run made more requests, and it reached the same limit.

## Why the holdout failed

Neon's saved variant uses 160×160 tiles on large shapes. Its notes give the reason: at 80 KB of LDS, two workgroups fit on one CU, and 5120 / 160 = 32 gives 1024 tiles, exactly two rounds. The tile is fitted to the development shape.

The holdout has no such gap to close. The times measured in Neon's own episode show it:

| | Large dev shape | Holdout | Work ratio | Time ratio |
|---|---|---|---|---|
| Original kernel | 206.5 µs | 412.5 µs | 2.52× | 2.00× |
| Neon's variant | 198.1 µs | 472.9 µs | 2.52× | 2.39× |

The holdout is 2.52 times the multiply-adds of the large development shape. The original kernel does it in 2.00 times the time, because 8192 / 256 = 32 gives 1024 tiles, four full rounds. Per unit of work it is about 26% more efficient on the holdout than on the development shape. That matches the 20–25% that Opus estimated for the partial round. Neon's variant removes the partial round on the development shape. On the holdout there is none to remove, and 160 does not divide 8192: the grid becomes 52 × 52 tiles with 3% padding.

I did not run the control that would isolate this cause, for example the same variant on an 8000-wide shape, which 160 divides. So the mechanism is consistent with the numbers, not proven. What the records do show: the variant measured ×1.04 on the shape it was designed around and ×0.87 on the shape it was not. And before the wrap-up, Neon's reasoning summaries never mention the holdout shape.

## Why not conclude that Opus is the better kernel writer

Three things stop me.

**Opus was conservative.** It stopped at 9.45M of 30M tokens. Its three plateau directions were quick, small attempts. Its report names the large-shape headroom and says it left it alone. The sealed gain is 7–8% on the small shape and nothing on the large one.

**On the large shape, Neon's numbers are the best of the three.** After the runs I measured the three end states again on one GPU, each paired with the original kernel:

| Shape | Opus, final variant | Neon + Claude Code, final variant | Neon + Antigravity, working tree at the stop |
|---|---|---|---|
| M512 N2112 K7168 | ×1.065, ×1.084 | ×1.024, ×1.038 | ×1.072, ×1.079 |
| M5120 N5120 K8320 | ×1.015, ×1.010 | ×1.049, ×1.062 | ×0.935, ×0.934 |
| M8192 N8192 K8192 (holdout) | ×1.005, ×0.999 | ×0.869, ×0.870 | ×0.935, ×0.932 |

These are the cold series, two rounds per cell. Neon's variant is the fastest of the three on the large development shape. Its 8-wave screen reached ×1.055 there with the original 256×256 tile, so the tile argument above does not apply to it. It was never formally measured, and never run on the holdout. On the warm series, which the harness does not use for its verdict, Neon's variant measured ×1.23 to ×1.28 on the small shape. I did not find out why warm and cold differ this much.

**Our setup pushed in one direction.** That is the next section.

What the three runs support is narrower: one model was disciplined and conservative, the other was ambitious and did not keep its results. They do not show that one can optimize a kernel and the other cannot.

## What our setup contributed

- **The brief did not state the budget.** It said that the harness counts tokens and that the status command shows the phase. It did not give the 30M figure, and the status command prints no budget during the search. Opus looked for the number at 10.5 and 20.7 minutes and did not find it. No agent saw a budget figure before 30M. Opus finished at 9.45M, so this had no consequence for it. That is not evidence of better budget management.
- **We bypassed the harness's front end.** It prints the remaining budget with every result and reduces the output to a short card. We called the lower-level commands. One formal measurement then put about 22,000 characters into the context.
- **There was no knowledge base.** Both Neon runs found separately that the L2 flush instructions are expensive and that Stream-K is slow on this kernel. A knowledge base would have carried these findings from one run to the next.
- **The arms are not wired the same way.** Both models ran behind an API gateway. Neon under Claude Code needed an extra local proxy that corrects one request shape and the streamed token usage, so that the harness could count its tokens.

The first two points matter most for a model that plans to evaluate last. A visible budget is the signal that tells it when "last" is.

## Limits of this evidence

- One run per pairing. I cannot separate the model from run-to-run variation.
- Opus's reasoning is hidden, and Neon's is summarized. Both trajectories are read from actions.
- Neon's good screens were never formally measured, so their size is not established.
- The numbers come from the harness records and the agent transcripts of these runs. They are not public, so this post cannot link them.

## What I would change before the next run

These follow from what failed. None is tested yet.

1. Print the remaining budget with every result, and state the cap in the brief.
2. Put the saving rule into the brief: formally measure any screen gain above the noise threshold before starting a new structure. Neon knew the completion rules from minute 6 and still scheduled them last.
3. Ask for one line of evidence on a non-development size before a tile choice becomes the final variant. A tile fitted to 5120 says nothing about 8192.
4. For Opus, require one structural direction among the plateau directions. Three quick attempts satisfied the policy, and the largest known headroom stayed untouched.
5. Read the trajectory before the table. The table says 1 to 0. The trajectory says both models saw the same kernel, and one of them kept what it found.
