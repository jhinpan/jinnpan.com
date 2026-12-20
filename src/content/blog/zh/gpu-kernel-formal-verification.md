---
title: "GPU Kernel 形式化证明： 为什么能用、 怎么提速， 以及 FlyDSL + MI355X 怎么落地"
description: "从第一性原理梳理 2025–2026 年的 GPU kernel 形式化验证工作： 它们靠哪五个归约打破状态爆炸， NVIDIA 生态如何把证明转化为真实加速， 以及 FlyDSL + MI355X (gfx950) 应该把验证加在哪一层、 投入产出怎么看。"
date: 2026-12-19
tags: ["formal-verification", "GPU-kernels", "FlyDSL", "MI355X", "kernel-optimization", "AMD"]
category: "Technical"
lang: "zh"
---

上一篇 [单测通过， 模型出错](/zh/blog/unit-pass-model-fail/) 梳理了测试和真实模型运行之间的七道缺口。 结论很清楚： 单测只检查有限几个输入和一次硬件调度， 遇到异步数据竞争、 非对齐尾块、 32 位地址回绕或极端数值时， 测试就会失灵。 当 AI agent 开始批量重写 GPU kernel（见 [先测量还是先建模](/zh/blog/neon-vs-opus-kernel-trajectories/)）， 只靠测试做裁判已经不够。

过去一年（2025 年底到 2026 年底）， GPU kernel 形式化验证第一次跨过了玩具程序， 跑进了 FlashAttention-4、 DeepGEMM、 Liger Kernel、 vLLM、 AITER 和 FlyDSL 这些生产代码库。 本文不罗列几十篇论文的目录， 只把三件事讲透：

1. **为什么形式化证明有用， 它们靠什么数学办法能算完， 我们能从中学到什么？**
2. **NVIDIA 生态里的工具怎么用形式化证明直接帮 kernel 提速？**
3. **如果要给 FlyDSL + MI355X（`gfx950` / CDNA4） 加上形式化证明， 应该加在哪一层、 投入产出怎么算、 怎么迭代？**

> 完整阅读： [/sources/gpu-kernel-formal-verification.html](/sources/gpu-kernel-formal-verification.html) 是一份中英双语的 HTML 版本， 带 7 张手绘图（测试与证明的覆盖范围、 五个归约、 mbarrier 偏序、 验证驱动的搜索闭环、 CDNA4 barrier 竞争、 半波 LDS bank 模型、 FlyDSL 管线上的四层验证）， 以及一张可以按层筛选的 bug 历史表。

---

## 一、 为什么测试会碰到天花板

一个 GPU kernel 的行为， 取决于五个维度的乘积： **输入值域**（含 NaN 与 `-inf`）、 **形状与启动配置**（含非整除尾块）、 **硬件乱序调度**（异步 DMA 与多波交错）、 **内存布局与对齐**（bank conflict 与 swizzle）， 以及 **浮点舍入**。 测试只采样这个空间里的极少数点， 并且每次运行只观测到硬件恰好走出的那一条调度。

2026 年的几次大范围形式化审计， 给出了很具体的代价数字：

- **潜伏在 CI 绿灯下的并发错。** 在 FlyDSL 的 MI355X GEMM kernel `gemm_a16w16_gfx950.py`（[ROCm/FlyDSL #1269](https://github.com/ROCm/FlyDSL/pull/1269)）里， 两个交错运行的 wave 组在 barrier 上差了一个相位。 常规单测能过， 只有在并发 side-stream 扰动下， 才会在 1,000 次运行里静默损坏 324 到 397 次。
- **未测形状与极端数值。** [TensorLean](https://arxiv.org/abs/2612.05654) 扫描了 FlashAttention-2/3/4、 DeepGEMM 和 Liger Kernel 共 143 个生产 kernel（2,078 个编译实例）， 在上游 CI 全绿的前提下挖出 **66 个未知真 bug**（影响 888 个实例， 其中 57 个会直接算错或崩溃）。 DeepGEMM 的 4 个 masked-grouped GEMM 在 `M` 不是 128 的倍数时， 相邻 CTA 的 TMA store 会互相覆盖（上游测试只测了 `M = 4096`）； Liger 的 282 个实例在整块 `-inf` mask 下算出 `-inf - (-inf) = NaN`。
- **连动态 sanitizer 都报不出来的越界。** [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) 在一个 Conv2D kernel 里抓出了 Ampere / Hopper / Blackwell 上的越界 shared memory 读——硬件静默返回 0， **NVIDIA Compute Sanitizer 也没有报警**。
- **AI 生成代码放大了隐性安全漏洞。** [KernelArmor](https://arxiv.org/abs/2611.18754) 审计了 740 个实例（1,370 个优化与 LLM 生成的 CUDA kernel）， 发现 **78.6%（582 个）存在安全缺陷**， 其中 **83.5%** 是 32 位整数溢出和向量对齐越界。 在 cuCatch 基准上它抓出 56/56（100%）， 而 Compute Sanitizer memcheck 只抓出 35.7%。

测试只能证伪（找到一个反例）， 不能证明“所有合法输入和所有硬件调度都正确”。 这就是形式化证明要补上的缺口。

---

## 二、 为什么形式化证明能 Work： 五个数学归约

如果按教科书上的通用并发浮点程序去验证， 问题是不可判定的： 线程交错是指数级的， 动态循环无法穷举， IEEE-754 位级求解会立刻把 SMT 求解器撑爆。

现代 GPU kernel 验证器之所以能真正跑完 FlashAttention-4 和 8192 维的 GEMM， 不是因为求解器变快了几个数量级， 而是因为 ML kernel 具有极强的结构性。 研究者用 **五个归约** 把不可解的问题切成了可判定子问题。

![为什么 GPU Kernel 能被形式化证明： 五个数学归约](/blog/diagrams/gpu-kernel-fv-reductions-zh.svg)

### 归约 1： 把指数级线程交错压成“单条调度 + 静态偏序图”

**问题：** 一个 CTA 里有几百个线程， 再加上异步 TMA / DMA 引擎和弱内存乱序， 直接枚举所有交错根本算不完。

**做法：** 只要能先证明程序 **没有数据竞争（DRF）**， 弱内存模型就会退化成顺序一致性（SC）， 并且所有合法调度都会收敛到同一份输出——这就是 [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) 在 Agda 中机证的 **合流性（Confluence）**。 因此， 验证器只需按一条固定调度符号执行一次， 一边走一边记录每个地址的读写集合即可。

**异步 barrier 怎么处理：** 现代 Hopper / Blackwell kernel 大量使用异步 `mbarrier`（同时追踪到达线程数和 TMA 传输字节数）， 传统只认 `__syncthreads()` 的工具（如 [GPUVerify](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume03/issue04/13142/DagRep.3.4.17/DagRep.3.4.17.pdf) 和 [Faial](https://cogumbreiro.github.io/assets/faial-fmsd23.pdf)）会直接失效。 2026 年出现了三条有效解法：

- **静态出现次数比较：** [TensorRace](https://arxiv.org/abs/2612.03145)（5 条良构条件）和 [TensorLean](https://arxiv.org/abs/2612.05654)（7 条良构条件）发现， 只要 kernel 满足“控制流与同步参数不依赖写回内存的数据、 到达数和字节数匹配”等条件， 就能只靠程序顺序上的**静态出现次数**直接推出 Happens-Before 边， 完全跳过运行时 barrier phase 枚举。
- **最小割（Min-Cut）规约：** [SentryWard](https://arxiv.org/abs/2611.33817) 和 [Revolta](https://arxiv.org/abs/2612.14258) 独立发现， 非单调的 `mbarrier` 双计数器 `(arrivals, tx_bytes)` 是否会提前完成相位， 可以规约成多项式时间的最大流 / 最小割问题。
- **按任务切分：** 面对跨 CTA、 跨 GPU 同步的 megakernel， 全局竞争检查复杂度是超二次的。 [MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition) 让 agent 按同步边界把 kernel 拆成任务和 `give` / `take` 权限链， 自己零信任地核验拆分， 再用任务内向量时钟在 CPU 上单次模拟覆盖该输入的全部调度， 把 4,096 token 的 MegaMoE 压进 8 分钟。

### 归约 2： 绕开大循环展开

**问题：** `K = 8192` 的 GEMM 若把循环展开做符号执行， 表达式树会迅速吃光几十 GB 内存。

**做法有三种权衡：**

- **半环递推闭式解：** [TensorLean](https://arxiv.org/abs/2612.05654) 把 tile 循环归约为 $(+, \times)$、 $(\max, +)$ 和覆盖映射三种半环递推（正好覆盖累加器、 在线 Softmax 的 running max 与 ring buffer）， 直接归纳出闭式不变量， 不需要 SMT 去猜。
- **在高层结构化 IR 上一次证任意规模：** [KCert](https://arxiv.org/abs/2612.18795) 不去分析平铺后的 PTX， 而是把优化写成结构化 MLIR（`scf.for`）上的变换， 在 Rocq 里用结构归纳对任意维度证明一次。 运行时只检查合法性条件， 耗时恒定在 **约 3 ms**——不管矩阵是 $32^3$ 还是 $4096^3$。
- **务实退化到代表性小输入：** Meta 的 [lean_kernel_verify（LKV）](https://github.com/facebookresearch/lean_kernel_verify) 干脆放弃全形状符号证明， 专门挑选覆盖尾块、 奇偶 tile 数的几个具体小配置， 在 Lean 4 里用 `native_decide` 0.4–0.5 秒出证明或精准源码行号反例。 牺牲了“任意形状”的完备性， 换来零人工规范和极低延迟。

### 归约 3： 把“代数等价”和“浮点舍入”拆开

**问题：** 优化后的 GPU kernel 几乎从来不和参考实现逐位相同， 因为分块和规约改变了浮点加法顺序， 而且还会用到 `ex2.approx` 或多项式近似。 直接把浮点位向量扔给 SMT， 稍微大一点的矩阵就会超时。

**做法：** 几乎所有能落地的工具都把算术分成两层：

- **先在实数 $\mathbb{R}$ 上证算法等价：** [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf) 证明了包含指数的多项式恒等式 $\sum P_i e^{h_i} = 0$ 可判定， 写了确定性规范化器（Z3 在 FlashAttention 上直接返回 Unknown， Volta 中位 90 ms 解决）； [Revolta](https://arxiv.org/abs/2612.14258) 先用三阶段提升把缓存提示剥掉、 把位操作还原成 `abs` / `neg` / BitDelta / XNOR， 再把近似激活替换成高层算子， 把验证提速 **57× 到 400 万倍**； [Mirage](https://arxiv.org/abs/2405.05751) 则把线性+除法+单层指数映射到双有限域 $\mathbb{Z}_p \times \mathbb{Z}_q$ 上做概率恒等检验。
- **再单独处理舍入误差：** [TensorLean](https://arxiv.org/abs/2612.05654) 做排列无关的归纳舍入误差界传播（支持 `.approx` 的 2 ulp， 也靠这个抓出了 Liger 的 `-inf` NaN）； [KCert](https://arxiv.org/abs/2612.18795) 用 Rocq 的 Flocq 和 11 类算子 Lipschitz 放大界给出端到端 IEEE-754 误差上界； [VeriTile](https://arxiv.org/abs/2612.23724) 证明“模重写规则集 $R$”的等价， 每条浮点重写规则要么在 Lean 里证明， 要么经统计检验并显式挂为假设。

### 归约 4： 零规范（Zero-Spec）通用属性与后向切片

**问题：** 写全功能数学规范太贵。 在 [TensorLean](https://arxiv.org/abs/2612.05654) 里， 光是描述内存布局的 `spec_layout` 就占了 **51% 到 76%** 的人工投入。

**做法：** 很多最致命的错误和最痛的性能退化， 根本不需要知道 kernel 在算 GEMM 还是 Attention——越界、 地址回绕、 数据竞争、 死锁、 bank conflict、 swizzle 合法性、 `s_waitcnt` 缺失都是 **零规范通用不变量**。

[LKV](https://github.com/facebookresearch/lean_kernel_verify) 对编译后的 PTX 做后向程序切片， 把所有浮点计算指令全部丢弃， 只留下影响控制流、 地址、 mask 和 barrier 的整数指令。 [TileCert](https://github.com/djsaunde/tilecert) 只抽取 shared memory / LDS 的地址算术， 把布局、 swizzle、 TMA / TMEM 描述符和 bank conflict 变成可判定的位向量与 $\mathrm{GF}(2)$ 线性代数问题。

### 归约 5： 锁定可信计算基（TCB）， 用实测校准硬件模型

**问题：** 工业级 GPU 手册本身有模糊之处（例如某些未定义行为在真卡上“恰好能跑”）， 而由 LLM 协助生成的证明又可能夹带私货。

**做法：**

- **Core / Assumption 拆分：** MLC 的 [TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split) 不再假装一步建出完美无缺的 Blackwell PTX 公理， 而是把共享规则放进一次审查的 Core， 把每个 kernel 特有的灰色前提（比如缺失 `tcgen05.wait::ld` 或某处的近似 `exp2`）显式列在定理前提里供人审查（FlashAttention-4 仅 8 条假设）。
- **Agent 只提议， 内核锁死：** [KCert](https://arxiv.org/abs/2612.18795) 锁死核心规范并用 CI 的 `Print Assumptions` 禁止任何 `Admitted`； [KernelArmor](https://arxiv.org/abs/2611.18754) 在把注释喂给 VerCors 前做字节级源码一致性校验， 防止 LLM 偷改 kernel。
- **用真卡性能计数器反校形式化模型：** 这是最容易被忽视但含金量最高的一步。 [TileCert](https://raw.githubusercontent.com/djsaunde/tilecert/main/docs/HARDWARE_MODELS.md) 在 11 款真卡上用 `ncu` / `rocprofv3` 逐一核对 170 个硬件计数器（170/170 精确吻合）， 直接发现 **AMD MI350X / CDNA4 并不是统一的 64-bank**； [KCert](https://arxiv.org/abs/2612.18795) 实测发现 A100 的 `div.approx` / `lg2.approx` 误差超出 NVIDIA 手册标称值， 且 TF32 Tensor Core 会把小次正规数刷成 0； [LARK](https://arxiv.org/html/2611.02028) 靠随机硬件比对抓出自己把 `ex2.approx` 错写成 $e^x$ 的建模 bug。

### 五类主流路线的快速地图

| 路线 | 代表工具 | 验证在哪一层 | 验证什么 | 典型速度 | 一句话取舍 |
|---|---|---|---|---|---|
| **编译变换即证明** | [KCert](https://arxiv.org/abs/2612.18795), [Exo](https://doi.org/10.1145/3519939.3523446), [Mirage](https://arxiv.org/abs/2405.05751) | MLIR / 调度 IR | 安全 + 任意形状精化 / FP 界 | 毫秒级（~3 ms/pass） | 搜优极快， 但从零建编译器证明工程极重（KCert ~704K 行 Rocq） |
| **ISA 全功能 + 并发** | [TensorLean](https://arxiv.org/abs/2612.05654), [TxVerify](https://github.com/mlc-ai/tx-verify), [Revolta](https://arxiv.org/abs/2612.14258), [Volta](https://theory.stanford.edu/~aiken/publications/papers/oopsla26c.pdf), [SentryWard](https://arxiv.org/abs/2611.33817) | 编译后 PTX / **AMD `.s`** | DRF + 终止 + 功能等价（部分含 FP 界） | 秒到数十分钟 | 不挑前端语言、 保证最强， 但需写规范或固定配置 |
| **DSL / 源码级验证** | [TensorRace](https://arxiv.org/abs/2612.03145), [MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition), [VeriTile](https://arxiv.org/abs/2612.23724), [KernelArmor](https://arxiv.org/abs/2611.18754) | TVM TIR / Triton / CUDA | DRF / 内存安全 / 算法等价 | 秒到数分钟 | 保留循环和布局结构、 报错贴近源码， 但信任后端 lowering |
| **Zero-Spec 布局 / 协议** | [TileCert](https://github.com/djsaunde/tilecert), Meta [LKV](https://github.com/facebookresearch/lean_kernel_verify), [Pico](https://doi.org/10.1145/3776693) | PTX / SASS / **AMD `.s`** / `.ttgir` | 布局、 Bank Conflict、 越界、 挂死、 协议 | 0.2–5 秒 | **零规范、 ROI 最高**， 但不证算术等价 |
| **ROCm 原生 ISA 守卫** | [rocjitsu `rj_waitcheck` + ConSan](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/) | AMDGPU HSACO ELF | 缺失 `s_waitcnt` 冒险 / 动态竞争 | 秒级 | 开箱即扫真实 ELF， 已进 [ROCm/aorta#316](https://github.com/ROCm/aorta/issues/316) `gfx950` nightly CI |

---

## 三、 NVIDIA 生态怎么用形式化证明帮 Kernel 提速

很多人对形式化证明的印象还停留在“牺牲性能换安全”。 2025–2026 年在 NVIDIA GPU 上跑出的实践恰恰相反： 形式化验证已经成了 **五种直接拉高吞吐的优化工具**。

### 1. 构造毫秒级无风险搜索空间， 让优化 Agent 放心激进改

写得越激进， 越容易引入静默错； 传统做法只能每改一次就编译、 上 GPU 跑随机测试， 既慢又漏 bug。

[KCert](https://arxiv.org/abs/2612.18795) 换了思路： 在 Rocq 里把 96 个 MLIR→MLIR 优化 pass（涵盖 `mma.sync`、 `cp.async`、 Hopper TMA + `wgmma`、 online softmax、 Winograd、 量化解包）各证明一次， 提取成 OCaml 二进制。 搜索 agent 每提出一个 pass 组合， CPU 上 **约 3 ms** 就能判定合法性， 非法直接剪枝， 合法才上 GPU 测速。

真实收益：

- 在 KernelBench 全部 250 个任务上（A100 / GH200）， 几何平均比 PyTorch Eager 快 **1.31×–2.10×**（TF32 下最高 **2.20×**）， 比 `torch.compile` 快 **1.22×–1.43×**。 接入 AccelOpt / CudaForge 后， 隐藏测试 **25/25 全过**（裸写 CUDA 失败 3–4 题）， **API 费用降 30%–41%， 搜索墙钟时间快 1.8×–3.1×**。
- 在 A100 量化 LLM GEMV 上， 7 个 pass 组合出的 AWQ 4-bit kernel 跑到 **10.40 µs**， 超过 vLLM 的 Marlin（12.24 µs， **1.22×**）； QLoRA NF4 胜 bitsandbytes **1.30×**； BitNet 1.58-bit 胜官方实现 **1.23× 且逐位精确**。
- 当现有 pass 库不够用时， Compiler Agent 在 KernelBench L2 Task 13 上花 76 分钟、 45.36 美元自动写出并证明了“reduction 穿过 3D 卷积交换”的新 pass（3,409 行 Rocq）， 把延迟从 **1.580 ms 压到 1.037 ms（加速比从 10.49× 拉升到 16.68×）**。

同一思路的另一条路是 [Mirage](https://arxiv.org/abs/2405.05751)： 在 Kernel / Threadblock / Thread 三层 μGraph 空间搜索跨算子融合， 用双有限域等价检验瞬间筛掉错图， 自动发现专家手写模板之外的融合 kernel。

### 2. 验证驱动的“自动删保守冗余同步”

写 warp-specialized kernel 时， 工程师为了防偶发竞争， 习惯多插 `bar.sync` 或提前 wait。 手动删太危险——删错一个可能一万次里才错一次。

[SentryWard](https://arxiv.org/abs/2611.33817) 算出调度无关的 Happens-Before 图后， 逐个尝试删除同步点： 只要删完依然满足 Well-Synchronization、 DRF、 资源生命周期安全和等价性， 就保留这次删除。 在 **95 个 kernel** 上， 它平均删掉了 **37.7% 的动态执行同步点**（83/95 个成功削减）， 在 **NVIDIA B200** 上获得 **最高 15% 的真实端到端加速**。

### 3. 微架构形式化建模， 直接合成无冲突 Swizzle 重写

共享内存 bank conflict 往往藏在特定 shape 或边界对齐里， 手算非常容易翻车。 [TileCert](https://djsaunde.github.io/tilecert.html) 在 Lean 4 中形式化了 CuTe 布局代数、 $\mathrm{GF}(2)$ 线性布局和 11 款 GPU 的 bank 模型， 扫完汇编后直接合成冲突自由的 XOR swizzle 或 padding：

- **`llama.cpp#34262`（Tiled FlashAttention）：** `DKQ = 112` 时每行 28 个 float， 原代码固定 `+4` padding 恰好把行步长推到 32 floats（128 B）， 撞满 32 个 bank。 改成 `pad = 0` 后， **H100 0 冲突提速 1.38×， MI350X 冲突降 96%、 提速 1.33×**。
- **`pytorch/pytorch#209355`（CUDA `cummax` / `cummin`）：** 参数化检查抓出 `int64_t` 2-way bank conflict， 改用寄存器 warp-shuffle scan 后 **H100 提速 1.26×–2.23×**。
- **`Dao-AILab/quack#288`（CuTeDSL Hadamard）：** 发现 `N = 256 / 512` 时 swizzle 移位不足未覆盖 32 bank， 修复后 **H100 提速 1.22× / 1.06×**。
- **反面教训（`pytorch/FBGEMM#6979`）：** 第一版 XOR 几乎消除了全部 bank conflict， 但 H100 反而慢了 0.6%（0.994×）。 查 SASS 才发现 XOR 动了列索引第 0 位， 破坏 8 字节对齐， 导致 `ptxas` 把每条 `LDS.64` 拆成两条 `LDS.32`。 TileCert 随即把 **保持向量对齐 `MBase`** 写进合成器硬约束， 最终做到 0 冲突 + **H100 1.09× 提速**。

### 4. 把验证放进 AI 优化闭环， 而不是上线前事后卡死

如果等 AI 调完 8 轮再做形式化审查， 大概率只能退回到早期慢版本。 [KernelArmor](https://arxiv.org/abs/2611.18754) 在 11 个 KernelBench 任务 × 7 条轨迹（共 77 条轨迹）上做了对照：

- **闭环内带验证：** **77/77（100%）安全通过**， 几何平均速度保留无约束裸优化的 **99%（0.99×）**； Fused GEMM 达到 **21.50× / 21.53×**， 反而比无约束版快 6%–13%。
- **无约束裸优化：** 只有 **15.6%（12/77）** 安全； 如果事后过滤掉不安全版本， 性能直接塌方（cumsum 掉到 0.16×， LayerNorm 掉到 1.74×）。

[MegaVerify](https://blog.mlc.ai/2026/12/14/automated-checking-of-gpu-megakernels-with-task-decomposition) 也验证了“零部署开销”的重要性： 开发期靠任务分解和权限链抓出 97 个 kernel 里的 52 个真并发 bug， 部署时直接降级成原生 GPU 同步指令， 在 B200 上 **2,227 个配置里 83% 性能在手写版 1% 内， 96% 在 3% 内**。

### 5. 看清“用正确性赌 1% 速度”的真实代价

[TxVerify](https://blog.mlc.ai/2026/11/24/what-must-we-trust-verifying-production-gpu-kernels-with-a-core-assumption-split) 在验证 vLLM Inkling 2 decode（Gluon）时抓出一个条件跳过的 `mbarrier.wait`（违反 PTX 规范）。 修合规后在 B200 上测速慢了 **0.3%–1%**。 很多极致手写 kernel 实际上在赌硬件微架构的偶然时序； 形式化证明的价值不是强迫你永远选慢的那一边， 而是**把隐性赌注显性化**， 让你决定是修复还是签字承担假设。

---

## 四、 换到 FlyDSL + MI355X（`gfx950`）， 真实约束变了什么

照搬 NVIDIA 方案会踩坑。 结合本地 FlyDSL 源码（commit `c6eef71`）与 MI355X 的硬件特性， 至少有 **两个结构性红利** 和 **四个必须直面的硬件事实**。

### 两个 NVIDIA 没有的红利

1. **没有 `ptxas → SASS` 黑盒。** 在 NVIDIA 上， 证明完 PTX 仍可能被闭源 `ptxas` 改坏（比如上面的 FBGEMM `LDS.64` 拆分）。 在 MI355X 上， FlyDSL 产出的 `17_final_isa.s` 就是最终执行的 AMDGPU 机器 ISA， 寄存器分配、 `s_waitcnt`、 `s_nop` 和 `ds_read` 全部明文可见。 并且通过 `FLYDSL_GPU_ARCH=gfx950` + `COMPILE_ONLY=1` + `FLYDSL_DUMP_IR=1` / `FLYDSL_DEBUG_DUMP_ASM=1`， 整条编译链在纯 CPU 节点上就能吐出每层 MLIR、 LLVM IR、 `.s` 和 HSACO。 *(注： 本机环境未编译 `build-fly/`， 因此本地 CPU 实跑结果记为未实测， 该能力依据 `jit_function.py` 与 `tests/unit/test_dump_asm.py` 等单测确认。)*
2. **我们自己掌握高层 MLIR。** FlyDSL 管线天然暴露 `01_fly_canonicalize.mlir`（带完整 `!fly.layout`、 `!fly.swizzle`、 `SharedAllocator` 槽位）→ `04_fly_int_swizzle_simplify.mlir` → `08_convert_fly_to_rocdl.mlir` → `17_final_isa.s`。 不用像 TensorLean 那样花一半以上人工从平铺汇编里反推张量布局。

### 四个 MI355X（CDNA4）硬件铁律

1. **`s_barrier` 不排空本 wave 在途的 `vmcnt` 与 `lgkmcnt`。** 跨过 barrier 只保证控制流对齐， 不会自动等本 wave 发出的 DMA 或 `ds_read` / `ds_write` 落盘。
2. **生产核里存在 4 条语义完全不同的 LDS DMA 路径。** 除了 `raw.ptr.buffer.load.lds`（配合手工 `!llvm.noalias_scopes`）、 `buffer.load.async.lds`、 `global.load.async.lds` 之外， 像 `fp4_gemm_4wave.py` 还直接用 **`llvm.inline_asm` 发 `buffer_load_dwordx4 ... offen lds` + 手动改 `m0`**。 LLVM 完全看不见 inline asm 里的访存和 `m0` 依赖， 不会自动插任何 `s_waitcnt`。
3. **CDNA4 的 LDS 是“宽度依赖的 32/64-Bank 半波模型”， 不是统一 64-Bank。** [TileCert 在 MI350X 上实测 24/24 硬件计数器](https://raw.githubusercontent.com/djsaunde/tilecert/main/docs/HARDWARE_MODELS.md) 证明： 每个 64-lane wavefront 分两个 32-lane 半波执行； `b8` / `b16` / `b32` 仍按 **32-bank** 映射； `b64` 和 CDNA4 转置读 `ds_read_b64_tr_*` 按 **64-bank 1-cycle**； `b96` / `b128` 按 **64-bank 2-cycle**。 直接后果是： **从 NVIDIA 或 MI300X 照搬来的 `Swizzle<3,4,3>`， 在 MI355X `ds_read_b128` 上会凭空多 4 拍 stall； 换成 `Swizzle<4,4,4>`（或 Triton rotating layout）才在两代卡上双双 0 冲突。**
4. **160 KB LDS 窗口与硬件 OOB 陷阱。** `ds_*` 立即数偏移只有 16 位（超过 64 KB 必须手工分窗）； CDNA 硬件固定检查 `byte_offset >= num_records`， 所以 `buffer_ops.py` 里如果开了 `max_size=True`（`0xFFFFFFFF`） 却继续用 `0x7FFFFFFF` 当 mask 哨兵， 越界抑制会彻底失效。

### FlyDSL 真实的 `gfx950` 历史 Bug 谱

决定先造什么验证器， 不要凭直觉， 直接看 FlyDSL 真实修过的 `gfx950` bug：

| 类别 | FlyDSL 真实 PR / Commit | 根因 | 应该在哪一层拦截 |
|---|---|---|---|
| **异步 LDS / Barrier 竞争（头号杀手）** | [#1502](https://github.com/ROCm/FlyDSL/pull/1502) (`gemm_a16w16`)、 [#1269](https://github.com/ROCm/FlyDSL/pull/1269) (`gemm_a16w16`)、 [#1503](https://github.com/ROCm/FlyDSL/pull/1503) (`flash_attn_fp8`)、 [#1428](https://github.com/ROCm/FlyDSL/pull/1428) (`fp4_gemm_4wave`)、 [#1511](https://github.com/ROCm/FlyDSL/pull/1511) (`conv3d`)、 [#1513](https://github.com/ROCm/FlyDSL/pull/1513) (`mxfp_moe`)、 [#1306](https://github.com/ROCm/FlyDSL/pull/1306) (`mxfp8_gemm_8wave`) | `s_barrier` 前缺 `lgkmcnt(0)`； 交错双波群 barrier 错相； inline-asm DMA 发 35 次却等 `vmcnt(24)`（应 `20`）； 2-slot ring buffer WAR 覆盖； prologue 不平衡 | **Layer 2**（联合 ROCDL + `.s`） |
| **Swizzle 跨行 & LDS 槽溢出** | [#1496](https://github.com/ROCm/FlyDSL/pull/1496) (`gemm_a16w16_utils`)、 [#1512](https://github.com/ROCm/FlyDSL/pull/1512) (`moe_gemm_2stage`) | `Swizzle<3,3,3>` 在 `block_k=32` 跨行（亦被 [Revolta](https://arxiv.org/abs/2612.14258) 抓出）； `a_ping` 小于 32 行 DMA 足迹踩穿 `a_pong` | **Layer 1**（MLIR 布局层） |
| **Buffer OOB / 间接索引 / 分片** | [#1571](https://github.com/ROCm/FlyDSL/pull/1571) (`mxfp8_gemm_8wave`)、 [#1627](https://github.com/ROCm/FlyDSL/pull/1627) (`moe_sorting`)、 [#1407](https://github.com/ROCm/FlyDSL/pull/1407) (`FlyOps.cpp`) | `num_records_bytes` 漏算 32 行 preshuffle 静默归零； 间接 `eid` 越界； fragment 向上取整读穿 view | **Layer 1**（MLIR 布局 / OOB） |
| **Inline-ASM 冒险 & 硅片勘误** | [#1573](https://github.com/ROCm/FlyDSL/pull/1573) (`cvt_pk_bf16_f32`)、 [#1567](https://github.com/ROCm/FlyDSL/pull/1567) (`gfx950` LLVM patch) | Inline asm 隐蔽 MFMA→VALU 8 拍冒险； `gfx950` `v_pk_*_f32` `op_sel` 硅片勘误 | **Layer 0**（`.s` ISA 守卫） |
| **算术 / 数值偏差** | [#1578](https://github.com/ROCm/FlyDSL/pull/1578) (`flash_attn_utils`) 及 Revolta 测出的 6 个 FlyDSL 缺陷 | FP32→BF16 截断导致系统性偏差； 算术与索引逻辑错 | **Layer 3A**（Revolta `gfx950`） |

这张表一列出来， 优先级就非常清楚了： **不要一上来做全量功能等价证明， 先用现成工具清掉 Layer 0， 再按“布局 / OOB → 异步 LDS 并发 → 按需功能等价”逐层往上垒。**

---

## 五、 四层落地架构、 挂载点与投入产出

![FlyDSL 与 MI355X 四层形式化验证架构及编译管线挂载点](/blog/diagrams/flydsl-mi355x-fv-layers-zh.svg)

### Layer 0 · 现成 AMD ISA 零规范工具栈（挂在 `17_final_isa.s` 与 `HSACO`）

- **做什么：** 直接接入 [TileCert](https://github.com/djsaunde/tilecert)（`tilecert-lean audit-amdgpu --arch gfx950 --suggest-fix`）查 32/64-bank conflict、 对齐和 scratch spill； 接入 ROCm 官方 [rj_waitcheck](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/) 扫 HSACO ELF 查缺失 `s_waitcnt`； 把 FlyDSL 已有的 `tests/unit/test_cvt_pk_bf16_f32_wait_states.py` 泛化为通用 CDNA4 ISA 守卫（扫描 `;;#ASMSTART` 周边 MFMA wait states、 禁用 `v_pk_*_f32` `op_sel`、 检查 `m0` 存活与 16-bit DS 偏移）。
- **为什么加在这里：** 零手写规范、 1–2 周就能在纯 CPU CI 上线， 马上能抓出 MI355X 上 `Swizzle<3,4,3>` 导致的隐性 stall 和 inline-asm 硬件冒险。

### Layer 1 · FlyDSL-Native 布局 / Swizzle / OOB 验证（挂在 `01` 与 `04` MLIR）

- **做什么：** 新增可选 MLIR 验证 pass `fly-verify-layout`（接 Z3 BitVec）： 检查 Swizzle 良构性（`|S| >= M`）、 保行性（位宽不超 `block_k`）、 读写互逆； 检查 copy 足迹完全落在 `SharedAllocator` 对应槽位内与 `@fx.union` 边界； 检查 `num_records_bytes` 不与 `0x7FFFFFFF` 哨兵或 preshuffle 填充冲突； 并对 `fly-int-swizzle-simplify` 改写前后做 Z3 位向量翻译验证。
- **为什么不放到 `.s` 做：** 在 `01_fly_canonicalize.mlir` 阶段， 布局和 Arena 槽边界是显式类型， 检查一个 kernel 不到 **100 ms**； 等降到 `.s` 再反推就事倍功半。

### Layer 2 · CDNA4 异步 LDS + Staggered-Barrier 验证器（联合 `08 ROCDL` 与 `17_final_isa.s`）

- **做什么：** 这是最值得自研的核心层， 直接覆盖 FlyDSL 历史上最致命的全部 7 个并发 bug。
  - **联合建图：** 用 `17_final_isa.s` 的真实指令流（保证不漏掉 inline-asm DMA、 手工 `noalias_scopes` 导致的删 wait、 以及 LLVM 最终插出的 `s_waitcnt`）， 结合 `08_convert_fly_to_rocdl.mlir` 的源码行号， 切成精简的 **CDNA4-KIR**（借鉴 Meta LKV 丢弃纯浮点计算）。
  - **精确建模：** 建分波群（如 `wave_m == 0` vs `wave_m == 1`）的 barrier 相位匹配状态机； 建 `vmcnt` FIFO 队列（统一覆盖 4 条 DMA 路径并追踪 `m0`）与 `lgkmcnt` FIFO 队列； 硬编码 CDNA4 铁律——`s_barrier` 不排空任一队列。
  - **双模式运行：** **快模式**（类似 LKV， 0.5–5 秒）在代表性 tile 配置（含 `K_tiles = 1, 2, 3, 4` 与尾块）上做符号切片求值， 报出源码行号反例； **强模式**（类似 TensorRace， 5–30 秒）用闭式出现次数证明任意 `K` 下的 DRF， 并支持 **SentryWard 式自动放松 `vmcnt` 与删除冗余 `s_barrier`**。
- **为什么不能只放 MLIR：** 只查 MLIR 看不到 inline-asm DMA 和 LLVM 最终生成的 `s_waitcnt`， 会漏掉 MI355X 上最危险的一半并发错。

### Layer 3 · 端到端功能等价 + AI 调优闭环

- **路径 3A（扩展 Revolta `gfx950` 前端）：** [Revolta](https://github.com/francois141/revolta) 已经有 7,290 行 Rust 的 AMD CDNA4 `gfx950` 前端， 并且在 28 个 FlyDSL kernel 上跑通过。 在它之上补齐 `v_mfma_scale`（FP4 / FP8）、 `ds_read_b64_tr_*`、 inline-asm DMA 和非零 `lgkmcnt` 跨波同步， 成本远低于重造轮子， 适合按需给旗舰 GEMM / MoE / Attention kernel 做数学等价验收。
- **路径 3B（零信任 CPU 闸门进 AI 优化闭环）：** 把 Layer 0 + Layer 1 + Layer 2 封装成 `< 5 秒 / 候选` 的纯 CPU 闸门（输出 `PASS` 或带精准源码行号的 JSON 反例）， 接到 FlyDSL autotuner 和 AI kernel 优化 agent 的循环里（参见 [270 Fences](/sources/flydsl-compiler-in-the-loop.html) 与 [Experiment 008](/sources/flydsl-compiler-redesign.html)）。 非法调度、 缺 waitcnt 和 bank conflict 退化在 CPU 上立刻淘汰， 稀缺的 MI355X GPU 只拿来给已证无竞争的候选测速。

### 投入产出表与三个“不要做”的坑

| 层级 | 研发投入 | 单核 CPU 耗时 | 拦截历史 Bug | 直接性能回报 | 建议 |
|---|---|---|---|---|---|
| **Layer 0** | 1–2 人周 | 0.2–2 s | ~25% | 立刻抓 `Swizzle<3,4,3>` 4-cycle stall 与 spill | **立刻上线** |
| **Layer 1** | 1–1.5 人月 | < 100 ms | ~25% | 保驾自动 layout / swizzle 变换， 实时反馈 | **第一优先自研** |
| **Layer 2** | 2–3 人月 | 0.5–5 s（快）/ 5–30 s（强） | **~40%（最高危）** | 解锁自动 `vmcnt` 放松与冗余 barrier 剪枝 | **核心护城河** |
| **Layer 3A** | 3–4 人月 | 10 s – 数分钟 | ~10% | 核心核发布级数学等价认证 | **按旗舰核启用** |
| **Layer 3B** | 1–2 人月 | < 5 s / 候选 | 拦截 90%+ Agent 非法改写 | 省 MI355X 机时， 放大 Agent 探索上限 | **配合 Agent 闭环做** |

**三个明确不建议投入的低 ROI 陷阱：**

1. **不要从零用 Rocq / Lean 重写全量 Verified Compiler（KCert 路线）。** KCert 投入了约 70.4 万行 Rocq 才覆盖 96 个 pass， 而 FlyDSL 还在高速迭代 CDNA4 / CDNA5 / GFX1250 特性， 编译器本身变化太快， 维护成本会拖垮迭代速度。 只对少数核心 pass（如 `fly-int-swizzle-simplify`）做 Z3 翻译验证就够了。
2. **不要在前期强求全量 IEEE-754 位级误差界。** 缩放 FP4 / FP8 MFMA 的紧误差界研究成本极高且往往过保守； 先做实数等价 + 极端值（`-inf` / NaN）检查 + 真卡 FP64 参考比对。
3. **不要在未做 `rocprofv3` 计数器校验前手拍 CDNA4 硬件模型。** 任何自定义冲突或延迟规则， 都必须像 TileCert 一样配一套 MI355X 实测微基准。

---

## 六、 怎么迭代验证与优化（四个阶段）

验证器本身也是代码， 必须用可证伪的硬指标驱动迭代， 而不是凭感觉“跑通几个例子”。

1. **Phase 0 · 建历史 Bug 黄金回放集（第 1 周）。** 把上表中的 12 个 FlyDSL 真实 `gfx950` bug 抽成 `(Buggy, Fixed)` 配对， 再加 10–20 个合成变异体， 在 CPU 上批量导出 MLIR / `.s` / HSACO。 **验收标准：** 后续每一层验证器必须做到 **Buggy 必 FAIL、 Fixed 必 PASS**， 召回率与误报率全量化。
2. **Phase 1 · Layer 0 进 CPU CI（第 2–3 周）。** 接入 `TileCert`（带 baseline 文件， 先卡死新增退化）、 `rj_waitcheck` 和泛化后的 ISA 守卫， 注册进 `scripts/check_repo.py`； 同时在 MI355X 上用 `rocprofv3` 复核 `ds_read_b64_tr_*` 等 FlyDSL 高频指令。 **验收标准：** 全库 CPU 扫描 < 2 分钟、 误报 < 5%， 输出一份存量 `gfx950` kernel 的 bank conflict 优化清单。
3. **Phase 2 · 交付 Layer 1 + Layer 2（第 2–4 个月）。** 上线 `fly-verify-layout` 和 CDNA4 异步 LDS 验证器， 正式取代 `tests/kernels/test_fp4_gemm_4wave.py` 里靠 monkeypatch 模拟 FIFO 的脆弱单测， 覆盖 `gemm_a16w16`、 `mxfp8_gemm_8wave`、 `flash_attn_fp8`、 `mxfp_moe`。 **验收标准：** Phase 0 里的 10/10 布局、 OOB 与并发历史 bug 全部 100% 检出， 单核中位检查时间 < 5 秒。
4. **Phase 3 · 验证反哺 MI355X 性能优化（第 4–6 个月）。** 做三件直接出收益的事： 按 TileCert 报告批量升级存量 `gfx950` kernel 的 LDS swizzle 并上卡做 A/B 测速； 用 Layer 2 自动尝试放松保守的 `vmcnt(0)` 和删除冗余 `s_barrier`； 把 L0–L2 接进 AI kernel 优化闭环， 并向 Revolta 补齐 `v_mfma_scale` 支持。 **验收标准：** 至少 2 个旗舰 MI355X kernel 通过验证驱动改写拿到可复现的端到端加速， AI 调优闭环在 CPU 侧拦截 90% 以上非法候选。

---

## 证据边界

- 本文所有外部系统的数字和案例均来自公开论文、 官方博客与开源仓库， 文中已附直达链接。
- [SentryWard](https://arxiv.org/abs/2611.33817) 抓取的文本在 Section 8 末到 Section 10 有截断， 本文仅引用其完整保留章节（Abstract、 §1–§8 与 Appendix A–B）中的数字。
- FlyDSL 的管线与历史 bug 分析基于仓库 commit `c6eef71` 的源码与 git 记录； 本文未在本地实跑 `COMPILE_ONLY=1` 的 MI355X 编译（本机未构建 `build-fly/`）， 相关 CPU 编译能力依据源码和现有单测确认。
