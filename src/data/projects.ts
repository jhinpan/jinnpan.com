export type ProjectLink = {
  label: string;
  href: string;
};

export type Project = {
  id: string;
  title: string;
  description: string;
  date: string;
  group: "now" | "earlier";
  order?: number;
  role?: string;
  repo?: string;
  repoURL?: string;
  demoURL?: string;
  reading?: string;
  paragraphs: string[];
  highlights?: string[];
  related?: ProjectLink[];
};

export const PROJECTS_DATA: Project[] = [
  {
    id: "project-8",
    title: "FlyDSL",
    description:
      "A Python DSL for GPU kernels on AMD Instinct GPUs, with typed MLIR underneath. I write and review kernels for MI355X and MI455X.",
    date: "2026-05-26",
    repoURL: "https://github.com/ROCm/FlyDSL",
    group: "now",
    order: 1,
    role: "Contributor",
    repo: "ROCm/FlyDSL",
    reading: "/sources/flydsl.html",
    paragraphs: [
      "FlyDSL is a Python DSL for expressing tiling, partitioning, data movement and kernel structure, compiled through MLIR and LLVM for AMD Instinct GPUs.",
      "I write and review kernels for MI355X (gfx950) and MI455X (gfx1250): softmax, RMSNorm and GEMM tiles, plus the tests and benchmark gates around them.",
    ],
    related: [
      { label: "FlyDSL source reading", href: "/sources/flydsl.html" },
      {
        label: "270 Fences: the compiler in the FlyDSL kernel loop",
        href: "/sources/flydsl-compiler-in-the-loop.html",
      },
      { label: "Experiment 008", href: "/sources/flydsl-compiler-redesign.html" },
    ],
  },
  {
    id: "project-3",
    title: "SGLang",
    description:
      "High-performance serving framework for large language models. I work on its AMD path: ROCm fixes, MI355X performance and cookbook recipes.",
    date: "2024-12-01",
    demoURL: "https://sgl-project.github.io",
    repoURL: "https://github.com/sgl-project/sglang",
    group: "now",
    order: 2,
    role: "Contributor",
    repo: "sgl-project/sglang",
    reading: "/sources/sglang.html",
    paragraphs: [
      "SGLang is a high-performance serving framework for large language models and multimodal models. I contribute to the SGLang community, focusing on LLM inference optimization and serving infrastructure.",
      "SGLang provides fast model execution with RadixAttention for prefix caching, continuous batching, and efficient KV cache management. It supports a wide range of models including LLaMA, Qwen, DeepSeek, and more.",
    ],
  },
  {
    id: "project-10",
    title: "sgl-amd-mono",
    description:
      "AMD monokernels for SGLang: fused per-model decode kernels for MI355X, built for GLM-5.3 and MiniMax.",
    date: "2026-10-16",
    repoURL: "https://github.com/sgl-project/sgl-amd-mono",
    group: "now",
    order: 3,
    role: "Contributor",
    repo: "sgl-project/sgl-amd-mono",
    reading: "/sources/glm53-agentx-hillclimb-mi355x.html",
    paragraphs: [
      "sgl-amd-mono holds the AMD monokernels that SGLang runs on MI355X: one fused kernel per model step instead of many small ones.",
      "I work on the GLM-5.3 and MiniMax monokernels and measure each change at the model level.",
    ],
    related: [
      {
        label: "GLM-5.3 monokernel hill-climbing on MI355X",
        href: "/sources/glm53-agentx-hillclimb-mi355x.html",
      },
      {
        label: "PD x monokernel: GLM-5.3 on MI355X",
        href: "/sources/glm53-pd-monokernel-mi355x.html",
      },
    ],
  },
  {
    id: "project-9",
    title: "AITER",
    description:
      "AI Tensor Engine for ROCm: the kernel library that serving engines call. I work on GEMM and MoE kernel selection and tuning for gfx1250.",
    date: "2026-09-01",
    repoURL: "https://github.com/ROCm/aiter",
    group: "now",
    order: 4,
    role: "Contributor",
    repo: "ROCm/aiter",
    reading: "/sources/aiter.html",
    paragraphs: [
      "AITER is the AI Tensor Engine for ROCm. Serving engines such as SGLang call its kernels on AMD GPUs.",
      "I work on which kernel runs for which shape on gfx1250: grouped MoE tuning, BF16 GEMM selection, and the FlyDSL-backed kernels inside AITER.",
    ],
    related: [
      { label: "AITER MoE tuner", href: "/sources/aiter.html" },
      { label: "AITER CI kernel surface", href: "/sources/aiter-ci-kernel-audit.html" },
    ],
  },
  {
    id: "project-12",
    title: "Agents for kernels",
    description:
      "A pipeline that lets agents write and optimize GPU kernels: it schedules their jobs on MI355X nodes and judges every pull request with a deterministic validator.",
    date: "2026-02-23",
    group: "now",
    order: 5,
    paragraphs: [
      "A pipeline that lets coding agents write and optimize GPU kernels. It schedules their jobs on MI355X nodes and judges every pull request they open with a deterministic validator.",
      "The repositories are private.",
    ],
    related: [
      { label: "Kernel Design Agents", href: "/sources/kernel-design-agents.html" },
      { label: "Green Test, Red Model", href: "/sources/unit-pass-model-fail.html" },
    ],
  },
  {
    id: "project-11",
    title: "ROCmKernelWiki",
    description:
      "An agent-queryable knowledge base for ROCm kernel optimization on AMD Instinct GPUs, with merged-PR provenance.",
    date: "2026-06-01",
    repoURL: "https://github.com/jhinpan/ROCmKernelWiki",
    group: "now",
    order: 6,
    role: "Author",
    repo: "jhinpan/ROCmKernelWiki",
    reading: "/sources/kernel-design-agents.html",
    paragraphs: [
      "ROCmKernelWiki is a knowledge base that coding agents can query while they optimize ROCm kernels for MI300 (gfx942) and MI350 / MI355X (gfx950). Each entry traces back to a merged pull request and to validation on real silicon.",
    ],
    related: [{ label: "Kernel Design Agents", href: "/sources/kernel-design-agents.html" }],
  },
  {
    id: "project-7",
    title: "Miles",
    description:
      "Enterprise RL framework for LLM/VLM post-training. Integrates SGLang rollout + Megatron training with FP8 pipeline and MoE support.",
    date: "2025-10-09",
    repoURL: "https://github.com/radixark/miles",
    group: "now",
    order: 7,
    repo: "radixark/miles",
    paragraphs: [
      "Miles is an enterprise RL framework for LLM and VLM post-training. It connects SGLang rollout with Megatron training, supports FP8 mixed precision throughout the pipeline, and handles MoE architectures natively.",
    ],
  },
  {
    id: "project-6",
    title: "SpecForge",
    description:
      "Train speculative decoding draft models and port them to SGLang serving. Part of the SGLang ecosystem.",
    date: "2025-06-09",
    repoURL: "https://github.com/sgl-project/SpecForge",
    group: "earlier",
    repo: "sgl-project/SpecForge",
    paragraphs: [
      "SpecForge trains speculative decoding draft models and integrates them into SGLang for faster LLM inference. Draft models predict multiple tokens ahead, letting the main model verify in parallel — reducing latency without sacrificing quality.",
    ],
  },
  {
    id: "project-1",
    title: "TritonForge",
    description:
      "LLM-powered GPU kernel synthesis: Train models to convert PyTorch ops into optimized Triton kernels via SFT+RL.",
    date: "2025-02-01",
    repoURL: "https://github.com/RLsys-Foundation/TritonForge",
    group: "earlier",
    repo: "RLsys-Foundation/TritonForge",
    reading: "/sources/tritonforge.html",
    paragraphs: [
      "TritonForge is an LLM-powered GPU kernel synthesis framework. It trains models to convert PyTorch operations into optimized Triton kernels through SFT and RL.",
    ],
    highlights: [
      "Multi-turn compilation feedback loop for iterative kernel refinement",
      "Cross-platform support for both NVIDIA and AMD GPUs",
      "Kernelbook and KernelBench integration for systematic evaluation",
      "SFT + RL training pipeline for teaching models to write high-performance kernels",
    ],
    related: [{ label: "TritonForge write-up", href: "/sources/tritonforge.html" }],
  },
  {
    id: "project-2",
    title: "APRIL",
    description:
      "Active Partial Rollouts in Reinforcement Learning to Tame Long-tail Generation. A system-level optimization for scalable LLM training.",
    date: "2025-01-15",
    repoURL: "https://github.com/RLsys-Foundation/APRIL",
    group: "earlier",
    repo: "RLsys-Foundation/APRIL",
    paragraphs: [
      "APRIL (Active Partial Rollouts In reinforcement Learning) addresses the long-tail generation problem in RL-based LLM training.",
      "When training LLMs with RL, some rollouts generate extremely long sequences that become stragglers — holding up the entire batch. APRIL solves this with system-level optimizations for scalable LLM post-training.",
    ],
  },
  {
    id: "project-4",
    title: "slime",
    description:
      "LLM post-training framework for RL Scaling. Contributor to the THUDM project.",
    date: "2024-11-01",
    repoURL: "https://github.com/THUDM/slime",
    group: "earlier",
    role: "Contributor",
    repo: "THUDM/slime",
    paragraphs: [
      "slime is an LLM post-training framework for RL Scaling, developed by THUDM. It provides infrastructure for training large language models with reinforcement learning at scale, supporting algorithms like PPO and GRPO.",
    ],
    related: [{ label: "NeMo-RL vs slime", href: "/sources/nemo-rl-vs-slime.html" }],
  },
  {
    id: "project-5",
    title: "Awesome-ML-SYS-Tutorial",
    description:
      "Curated learning notes and tutorials for ML Systems — inference, training, distributed systems, and GPU programming.",
    date: "2024-06-01",
    repoURL: "https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial",
    group: "earlier",
    role: "Co-maintainer",
    repo: "zhaochenyang20/Awesome-ML-SYS-Tutorial",
    paragraphs: [
      "A comprehensive collection of ML Systems tutorials and learning notes. Covers topics across LLM inference, distributed training, GPU programming, and systems optimization. Co-maintained as a community resource for researchers and engineers working in ML infrastructure.",
    ],
  },
];
