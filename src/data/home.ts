import type { Lang } from "@lib/utils";
import { mergedCount, mergedUrl } from "./pr-board";

type Text = Record<Lang, string>;

// The two Library counts are a snapshot of the cards in public/sources/index.html, taken
// on this date. Pull request counts come from pr-board.json, which refreshes every night.
export const AS_OF = "2027-01-01";

export const STATS: { value: number; label: Text }[] = [
  { value: 47, label: { en: "entries in the Library", zh: "Library 条目" } },
  {
    value: 9,
    label: { en: "experiments, raw data committed", zh: "个实验， 原始数据随文提交" },
  },
  {
    value: mergedCount("ROCm/FlyDSL"),
    label: { en: "merged PRs · ROCm/FlyDSL", zh: "merged PR · ROCm/FlyDSL" },
  },
  {
    value: mergedCount("sgl-project/sglang"),
    label: { en: "merged PRs · sgl-project/sglang", zh: "merged PR · sgl-project/sglang" },
  },
];

// The full stack, top to bottom: training, serving, then DSL to compiler to kernel to
// hardware. Each layer links to a self-contained HTML reading under /sources/.
export const STACK: { name: string; items: string; href: string }[] = [
  {
    name: "TRAINING",
    items: "RL post-training · data",
    href: "/sources/long-sequence-moe-rl.html",
  },
  { name: "SERVING", items: "SGLang · sgl-amd-mono", href: "/sources/sglang.html" },
  { name: "DSL", items: "FlyDSL", href: "/sources/flydsl.html" },
  { name: "COMPILER", items: "MLIR · LLVM", href: "/sources/flydsl-compiler-redesign.html" },
  { name: "KERNEL", items: "AITER · monokernels", href: "/sources/aiter.html" },
  { name: "HARDWARE", items: "MI355X · MI455X co-design", href: "/sources/gcnasm.html" },
];

export type BarTone = "accent" | "teal" | "teal-soft" | "muted" | "hatch";

export type Measurement = {
  kicker: string;
  model: string;
  title: string;
  href: string;
  // `bars` widths are percentages of the largest value in the card.
  rows: { label: Text; value: string; bars: { width: number; tone: BarTone }[] }[];
  note: Text;
  takeaway: Text;
};

// Numbers are copied from each experiment's own summary; keep them in step with the linked page.
export const MEASUREMENTS: Measurement[] = [
  {
    kicker: "Experiment 007",
    model: "GLM-5.3",
    title: "PD × monokernel: GLM-5.3 on MI355X",
    href: "/sources/glm53-pd-monokernel-mi355x.html",
    rows: [
      {
        label: { en: "PD decode", zh: "PD decode" },
        value: "213",
        bars: [{ width: 44.9, tone: "muted" }],
      },
      {
        label: { en: "+ monokernels", zh: "+ monokernels" },
        value: "474",
        bars: [{ width: 100, tone: "accent" }],
      },
    ],
    note: {
      en: "tok/s per user, decode, concurrency 1. GSM8K unchanged.",
      zh: "每用户 decode 吞吐（tok/s）， 并发 1。 GSM8K 不变。",
    },
    takeaway: {
      en: "Two plain replicas on the same 16 GPUs still win on AgentX.",
      zh: "同样 16 张 GPU 上， 两个普通副本在 AgentX 上仍然更快。",
    },
  },
  {
    kicker: "Experiment 005",
    model: "DeepSeek-V4.1",
    title: "GB300 vs MI355X, one token at a time",
    href: "/sources/dsv41-gb300-vs-mi355x.html",
    rows: [
      {
        label: { en: "GB300", zh: "GB300" },
        value: "4.61",
        bars: [{ width: 50.4, tone: "teal" }],
      },
      {
        label: { en: "GB300, 1 stream", zh: "GB300, 1 stream" },
        value: "7.34",
        bars: [{ width: 80.2, tone: "teal-soft" }],
      },
      {
        label: { en: "MI355X", zh: "MI355X" },
        value: "9.15",
        bars: [{ width: 100, tone: "accent" }],
      },
    ],
    note: {
      en: "ms per DSpark verify cycle, BS=1.",
      zh: "每个 DSpark verify 周期的耗时（ms）， BS=1。",
    },
    takeaway: {
      en: "60% of the gap is stream concurrency, not kernel time.",
      zh: "差距的 60% 来自 stream 并发， 不是 kernel 耗时。",
    },
  },
  {
    kicker: "Experiment 002",
    model: "Kimi-K3",
    title: "Kimi-K3: three of every four layers are linear",
    href: "/sources/kimi-k3-kda-time-share.html",
    rows: [
      {
        label: { en: "share of layers", zh: "层数占比" },
        value: "74%",
        bars: [{ width: 74, tone: "teal" }],
      },
      {
        label: { en: "share of time", zh: "时间占比" },
        value: "9–24%",
        bars: [
          { width: 9, tone: "accent" },
          { width: 15, tone: "hatch" },
        ],
      },
    ],
    note: {
      en: "Decode and prefill GPU time by layer type, 1K–1M context on 8× MI355X.",
      zh: "按层类型统计 decode 和 prefill 的 GPU 时间， 1K–1M 上下文， 8× MI355X。",
    },
    takeaway: {
      en: "Most layers are not where the time goes.",
      zh: "大多数层并不是时间花掉的地方。",
    },
  },
];

export type Chip = { label: Text; count?: number; href?: string };

// A repository with its count of merged pull requests, linked to that list on GitHub.
const repoChip = (repo: string, label = repo): Chip => ({
  label: { en: label, zh: label },
  count: mergedCount(repo),
  href: mergedUrl(repo),
});

// Training and serving, the kernels between them, and the agents that write those kernels.
export const THREADS: { tag: string; title: Text; body: Text; chips: Chip[] }[] = [
  {
    tag: "A · RL systems",
    title: { en: "Train on the engine you serve with", zh: "用 serving 引擎来训练" },
    body: {
      en: "RL post-training on AMD GPUs with Miles and slime, from data preparation to the training run. Rollouts use SGLang, so training and serving share one engine.",
      zh: "在 AMD GPU 上用 Miles 和 slime 做 RL 后训练， 从数据准备到训练本身。 rollout 用的是 SGLang， 所以训练和推理共用同一个引擎。",
    },
    chips: [
      repoChip("THUDM/slime"),
      {
        label: { en: "Long-sequence MoE RL", zh: "Long-sequence MoE RL" },
        href: "/sources/long-sequence-moe-rl.html",
      },
    ],
  },
  {
    tag: "B · GPU kernels",
    title: { en: "Write the kernel, then prove it", zh: "先写 kernel， 再证明它是对的" },
    body: {
      en: "GPU kernels are the bridge between training and serving. I write them in FlyDSL for MI355X and MI455X, and review the ones that reach a serving backend.",
      zh: "GPU kernel 是训练和推理之间的桥。 我用 FlyDSL 为 MI355X 和 MI455X 写 kernel， 并在它们进入 serving 后端之前做 review 把关。",
    },
    chips: [repoChip("ROCm/FlyDSL"), repoChip("ROCm/aiter")],
  },
  {
    tag: "C · LLM serving",
    title: { en: "Measure the model, not the kernel", zh: "测模型， 不只测 kernel" },
    body: {
      en: "Model-level performance in SGLang on AMD: GLM-5.3, DeepSeek-V4.1 Flash and Kimi-K3, from one request to a loaded server.",
      zh: "在 AMD 上做 SGLang 的模型级性能： GLM-5.3、DeepSeek-V4.1 Flash 和 Kimi-K3， 从单个请求到满载的服务。",
    },
    chips: [repoChip("sgl-project/sglang"), repoChip("sgl-project/sgl-amd-mono", "sgl-amd-mono")],
  },
  {
    tag: "D · Agents for kernels",
    title: { en: "Let agents write, let a harness judge", zh: "让 agent 写， 让 harness 判" },
    body: {
      en: "A pipeline that lets agents write and optimize GPU kernels. It schedules their jobs on MI355X nodes and judges every pull request they open with a deterministic validator.",
      zh: "一条让 agent 写 kernel、优化 kernel 的 pipeline。 它把任务调度到 MI355X 节点上， 并用确定性的 validator 评判 agent 提交的每个 PR。",
    },
    chips: [
      { label: { en: "private repositories", zh: "私有仓库" } },
      {
        label: { en: "Paper reading 002", zh: "Paper reading 002" },
        href: "/sources/kernel-design-agents.html",
      },
    ],
  },
];

export type Shelf = "code" | "paper" | "tutorial" | "blog" | "experiments";

// Newest first. Every entry lives as a self-contained bilingual HTML page under public/sources/.
export type LatestItem = {
  shelf: Shelf;
  label: string;
  date: string;
  title: Text;
  description?: string;
  href: string;
};

export const LATEST: LatestItem[] = [
  {
    shelf: "blog",
    label: "Blog",
    date: "2027-01-01",
    title: {
      en: "Why Compilers and DSLs Still Matter When Agents Can Write Assembly",
      zh: "当 Agent 已经能写汇编， 为什么 DSL 与编译器依然不可或缺",
    },
    description:
      "Across 11 MI355X production kernels and 5 roofline archetypes, where FlyDSL LLT wins 1.2–1.98x, where raw .s beats hand-written ASM, and why LLVM fixes compound.",
    href: "/sources/dsl-llvm-vs-asm-mi355x.html",
  },
  {
    shelf: "blog",
    label: "Blog",
    date: "2027-01-01",
    title: {
      en: "2026: From the Lake to the Sea",
      zh: "2026： 从湖边到海边",
    },
    description:
      "From Madison's lake to the Bay Area's coast: everyday moments, hard lessons across AI agents and GPU kernels, moving out of student life, and the live rooms that kept me grounded.",
    href: "/sources/2026-in-review.html",
  },
  {
    shelf: "blog",
    label: "Blog",
    date: "2026-12-19",
    title: {
      en: "Formal Verification for GPU Kernels: Why Proofs Work and How FlyDSL Fits on MI355X",
      zh: "GPU Kernel 形式化证明： 为什么能用、 怎么提速， 以及 FlyDSL + MI355X 怎么落地",
    },
    description:
      "Why formal proofs finally work on production GPU kernels (five reductions), how NVIDIA tools turn proofs into speedups, and a four-layer verification architecture for FlyDSL on MI355X.",
    href: "/sources/gpu-kernel-formal-verification.html",
  },
  {
    shelf: "experiments",
    label: "Experiment 009",
    date: "2026-12-04",
    title: {
      en: "Right kernel, wrong shapes: sparse attention for DeepSeek-V4.1 Flash and GLM-5.3",
      zh: "Right kernel, wrong shapes: sparse attention for DeepSeek-V4.1 Flash and GLM-5.3",
    },
    href: "/sources/sparse-attention-v41flash-glm53.html",
  },
  {
    shelf: "blog",
    label: "Blog",
    date: "2026-12-02",
    title: {
      en: "Measure first or model first: Opus 5.5 and Gemini 4 Neon on one FlyDSL kernel task",
      zh: "先测量还是先建模： Opus 5.5 和 Gemini 4 Neon 做同一个 FlyDSL kernel 任务",
    },
    description:
      "Claude Opus 5.5 and Gemini 4 Neon on one FlyDSL FP8 GEMM task on MI355X, read request by request.",
    href: "/sources/neon-vs-opus-kernel-trajectories.html",
  },
  {
    shelf: "experiments",
    label: "Experiment 008",
    date: "2026-11-23",
    title: {
      en: "One decision, one decider: redesigning the FlyDSL compiler for agents",
      zh: "One decision, one decider: redesigning the FlyDSL compiler for agents",
    },
    href: "/sources/flydsl-compiler-redesign.html",
  },
  {
    shelf: "code",
    label: "Code 012",
    date: "2026-11-17",
    title: {
      en: "270 Fences: The Compiler in the FlyDSL Kernel Loop",
      zh: "270 Fences: The Compiler in the FlyDSL Kernel Loop",
    },
    href: "/sources/flydsl-compiler-in-the-loop.html",
  },
  {
    shelf: "paper",
    label: "Paper 006",
    date: "2026-11-17",
    title: { en: "Together Compiler", zh: "Together Compiler" },
    href: "/sources/together-compiler.html",
  },
  {
    shelf: "experiments",
    label: "Experiment 007",
    date: "2026-11-15",
    title: {
      en: "PD × monokernel: GLM-5.3 on MI355X",
      zh: "PD × monokernel: GLM-5.3 on MI355X",
    },
    href: "/sources/glm53-pd-monokernel-mi355x.html",
  },
];

// Start year of each stage; degree names follow the About page.
export const TIMELINE: { year: string; place: Text; detail: string }[] = [
  {
    year: "2020",
    place: { en: "Shanghai Jiao Tong University", zh: "上海交通大学" },
    detail: "BE, Electrical and Computer Engineering",
  },
  {
    year: "2022",
    place: { en: "University of Michigan", zh: "密歇根大学" },
    detail: "BSE, Computer Science Engineering",
  },
  {
    year: "2024",
    place: { en: "UW–Madison", zh: "威斯康星大学麦迪逊分校" },
    detail: "MS, Computer Sciences",
  },
  {
    year: "2026",
    place: { en: "AMD AIG Codesign", zh: "AMD AIG Codesign" },
    detail: "RL systems, GPU kernels, LLM serving",
  },
];
