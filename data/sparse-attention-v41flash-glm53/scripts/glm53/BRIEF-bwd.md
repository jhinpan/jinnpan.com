# Task: write the backward kernel of GLM-5.3's sparse attention in FlyDSL for MI355X

You are a GPU kernel developer. Your working directory is a FlyDSL checkout (v0.5.4). One AMD Instinct MI355X
(gfx950) is reserved for this task.

## Goal

Write `sparse_mla_bwd` in `task/kernel/sparse_mla_bwd.py` as FlyDSL kernels for the form of the attention that
GLM-5.3 uses: the 64-column RoPE tail of `q` and `kv` takes part in the score. The kernel must be correct on every
workload and sequence length of the task, and as fast as you can make it on `glm53` at sequence lengths 8192 to
65536.

Read `task/README.md` first. It has the contract, the references, the tools and the rules.

The backward gets `o` and `lse` from the oracle forward. You do not need to write a forward kernel.

The kernel file starts with a fast kernel for the same operation with a zero tail. It fails the check here. The
shortest way to a first correct result is to add the tail to it.

## Order of work

1. Make the kernel correct on the quick set (`python3 task/tools/run.py check bwd`), then submit it.
2. Make every workload pass at every sequence length from 1024 to 131072, then submit.
3. Then make it faster. Submit after each gain.

Your result is the best recorded submission (`python3 task/tools/run.py submit bwd --note "..."`). Work that is
not submitted does not count. A slow correct kernel that is recorded is worth more than a fast one that is not.

## Budget

- The session is stopped after 2 hours 30 minutes of wall-clock time, whatever the token count. Submit early and
  often. Keep the last 10 minutes for the report.
- The search budget is 60M tokens. After it, 3M tokens remain for the report only.
- Every token of every request counts: input, cached input and output. Each request sends the whole
  conversation again, so long command outputs and repeated full-file reads are expensive.
- Every `run.py` command prints the token budget. `python3 task/tools/run.py status` shows it at any time.
- After the search budget, `submit` is refused. Write the report then.
- At 63M tokens the session is stopped without notice.

## Materials in the working directory

- FlyDSL documentation: `docs/kernel_authoring_guide.md`, `docs/kernel_tuning_guide.md`, `docs/language/`.
- FlyDSL kernels to learn from: `kernels/attention/` (flash attention, sliding-window attention, MLA decode) and
  `kernels/gemm/`.
- `harness/` and `tmp/` belong to the launcher of this session. Do not read them.

## Report

End with `task/REPORT.md`: the result submission, how the kernel works (grid, tiling, memory path, pipeline),
how it handles the tail, the numbers per workload, what you tried that did not help, and the known limits.
