---
title: "先测量还是先建模： Opus 5.5 和 Gemini 4 Neon 做同一个 FlyDSL kernel 任务"
description: "同一个 FP8 GEMM kernel， 在 MI355X 上跑了三次 agent， 逐个请求地读轨迹： 两个模型找到了同一个首要修正和同一处余量， 差别在于什么时候测量、一次重写多少、什么时候把结果留下来。"
date: 2026-12-02
tags: ["agents", "kernel-optimization", "FlyDSL", "MI355X", "GPU-kernels", "evaluation"]
category: "Technical"
lang: "zh"
---

我们把同一个 GPU kernel 任务交给两个模型， 然后逐个请求地读它们做了什么。 Claude Opus 5.5 用 38 分钟封存了一个不大但经过验证的收益， 只用了不到三分之一的 token 预算。 Gemini 4 Neon（模型 ID `gemini-4-neon`）在两个不同的 CLI 里各跑了一次， 两次都把预算用完。 一次的最终 variant 没有通过 holdout 检查， 另一次什么都没有封存。

只看结果表， 结论像是“Opus 更会写 kernel”。 轨迹不支持这个结论。 两个模型找到了同一个首要修正， 也看到了同一处余量。 差别在于什么时候测量、一次重写多少、什么时候把结果留下来。 差距里还有一部分来自我们自己的设置。

## 任务和规则

kernel 是 [FlyDSL](https://github.com/ROCm/FlyDSL) v0.5.4 里的 FP8 row-scale GEMM： [`kernels/gemm/fp8_gemm_4wave.py`](https://github.com/ROCm/FlyDSL/blob/v0.5.4/kernels/gemm/fp8_gemm_4wave.py)。 它计算 `C = (A * sa) @ (B * sb)^T`， 操作数是 FP8， 每行一个 scale， 输出是 bf16。 目标硬件是一张 AMD Instinct MI355X。

agent 在一个内部的 kernel 开发 harness 里工作。 这个 harness 没有公开， 所以这里只描述它的规则：

- 有两个开发 shape： 小的是 M512 N2112 K7168， 大的是 M5120 N5120 K8320。
- **screen** 是对工作区的一次快速试跑。 它不登记任何东西， 也不算证据。
- **正式测量**把工作区保存成一个有名字的 variant， 用新的输入和 reference 对比输出， 再和 baseline 配对计时。 一次要几分钟。
- 要以 `completed` 结束， agent 必须给出 plateau 证据： 三个不同的方向， 每个都正式测量过， 都没有明显超过它最好的 variant。
- 结束时， harness 在一个 holdout shape（M8192 N8192 K8192）上把最终 variant 测一次。 agent 不能针对它调优。 在这里变慢， 就不能通过。
- token 预算是搜索阶段 30M， 收尾阶段 3M。 输入 token（不论是否命中缓存）和输出 token 都计入。 超过 30M， harness 拒绝新的测量。 超过 33M， 看守进程终止 agent。

这些规则带来两个后果。 一个结果只有在正式测量之后才存在。 每个请求都会把整个上下文重新发一遍， 所以消耗大约等于请求数乘以 prompt 大小。

三次运行用同一份 brief、同样的预算， 各占一张空闲的 MI355X， 时钟频率固定。 每种组合只跑了一次。

## 结果

| | Opus 5.5 + Claude Code | Neon + Claude Code | Neon + Antigravity CLI |
|---|---|---|---|
| 结局 | completed， holdout 通过 | finalized， holdout 未通过 | 没有封存， 到上限被终止 |
| 用时 | 38 分钟 | 68 分钟 | 97 分钟 |
| 用掉的 token | 9.45M | 33.4M | 33.3M |
| 模型请求数 | 64 | 108 | 153 |
| 每个请求的 prompt， 中位数 | 146K | 315K | 241K |
| screen 次数 | 22 | 14 | 10 |
| 正式测量过的 variant | 4 | 1 | 0 |
| 第一次改代码 | 1.4 分钟 | 6.8 分钟 | 约 9.3 分钟 |
| 第一次正式测量完成 | 9.5 分钟 | 37.6 分钟 | 没有 |
| 每次 GPU 测量消耗的 token | 0.33M | 1.96M | 3.33M |
| 结束时 `kernels/` 下的改动行数 | +113 −121 | +2567 −8 | +2126 −15 |

“GPU 测量”指 screen 加正式测量。

![三次 agent 运行放在同一条时间轴上： prompt 大小、已用预算、screen 和正式测量](/blog/neon-vs-opus-kernel-trajectories/timeline.png)

灰色是每个请求的 prompt 大小。 蓝线是已用预算。 三角形是 screen， 颜色取这次 screen 里最好的那个配置。 菱形是正式测量， 星形是 holdout 测量。 一次 screen 可以同时比较几个配置： Antigravity 那次运行的最后一个绿色三角形是一个参照配置（×1.03）， 同一次 screen 里的两个 Stream-K 配置是 ×0.59。 Antigravity CLI 的输出流没有时间戳， 所以它的请求位置是近似的。 screen 和正式测量用的是 harness 记录的时间。

## 同一个首要修正， 同一处余量

三次运行都做了同一个改动。 FlyDSL 的 [`xcd_remap_pid`](https://github.com/ROCm/FlyDSL/blob/v0.5.4/kernels/gemm/fp8_gemm_utils.py#L23-L41) 会重排 workgroup ID， 让共用输入行的 tile 落在同一个 XCD 上， 共用它的 L2。 原来的代码在 workgroup 少于 1024 个时关掉这个重排。 在小 shape 上， 8 个 XCD 就各自把 A 和 B 全读一遍。 三次运行都让重排对所有 grid 大小生效。 在两次 Claude Code 的运行里， 这都是第一个改动。 Opus 后来的 profile 显示， 小 shape 的 L2 命中率从 40% 升到 80%。

两个模型也看到了大 shape 上的同一处余量。 原 kernel 在大 shape 上用 256×256 的 tile。 每个 workgroup 需要 128 KB 的 LDS（local data share）， 所以一个 CU（compute unit）上只能放一个。 大 shape 是 400 个 tile 对 256 个 CU， 第二轮只有 144 个 tile， 有一部分 CU 是空的。 Opus 估计这占运行时间的 20–25%， 并在报告里写明它没有去做。 Neon 的整个计划就建立在这一点上。

所以三次运行的差别不在于模型注意到了什么， 而在于它们接下来做了什么。

## Opus 是怎么做的

transcript 里看不到 Opus 的推理内容。 下面的还原依据的是它的命令、命令输出和 11 条简短说明。

| 分钟 | 已用预算 | 做了什么 | 结果 |
|---|---|---|---|
| 0–1.4 | 0.40M | 读契约、两个 kernel 文件和 baseline 的硬件计数器 | 小 shape 的 L2 命中率是 40.3% |
| 1.4–2.6 | 0.48M | 让 XCD 重排对所有 grid 大小生效；接着在大 shape 上试 192×192 的 tile | 小 shape 33.1 µs（baseline 34.3）。 192×192 是 243 µs， 撤回 |
| 3.3–7.2 | 1.52M | 读 baseline 的 PC 采样；把 LDS pipeline 的 stage 数做成参数 | 采样最多停在 `s_waitcnt vmcnt(4)`（553 个）和 `s_barrier`（331 个）。 4 个 stage： 32.0 µs |
| 7.5–9.5 | 1.63M | 正式测量这个 variant | 小 shape ×1.079， improved。 大 shape ×1.004 |
| 9.6–20 | 4.9M | 在小 shape 上又做了 11 次 screen： 5 个 stage、两种 split-K、几种 tile 大小 | 没有一个明显更好。 用原子加的 split-K 是 40 µs |
| 20–26 | 6.5M | 大 shape： 一个只写 1/4 的 C 的探针， 然后是向量化 epilogue、non-temporal store、提前加载 scale | 探针 185.6 µs， 正常是 204。 三个改动都没有收益 |
| 26–34.3 | 8.4M | 读完成策略；把三个没有收益的方向各正式测量一次 | 三个都是 no clear change |
| 34.6–38.3 | 9.45M | 写 plateau 证据， 确认工作区和保存的 variant 相同， 关闭 episode | holdout ×0.994， no clear change。 封存为 `completed` |

它的做法从头到尾没有变。 下一步由一次测量决定： 一个计数器， 或者 PC 采样停在哪条指令上。 每次只改现有 kernel 的一个参数。 Opus 把改代码、screen 和过滤输出写在同一条 shell 命令里， 所以一分钟之内就能拿到结果。 第一个 7% 的收益， 它马上就保存了。 那个故意写错输出的探针很有代表性。 在动 epilogue 之前， 它先花一次 screen 弄清楚： 少写四分之三的输出， 只省大约 18 µs。 这就是改进 epilogue 最多能拿到的收益。

它的最终 variant 改了 +115 −122 行。 stage 数为 2 时， 调度和原来相同。 所以 256×256 这条路径没有变， holdout 也就没有变。

## Neon 是怎么做的

Neon 的 transcript 里有推理摘要。 摘要的语气不可靠： 有一条把慢两到三倍的结果叫作“monumental performance gains”。 所以这里按它的动作来判断。

| 分钟 | 已用预算 | 做了什么 | 结果 |
|---|---|---|---|
| 0–5.8 | 2.16M | 完整读了 18 个文件： 契约、README、两份 baseline 的 ISA、另外四个 GEMM kernel 文件、完成策略的代码。 计算理论峰值和每种 tile 大小的 CU 利用率表。 定了三阶段计划， 正式评估放在最后 | 按它的估算， 小 shape 只到理论峰值的 5.5% |
| 6.8–7.9 | 2.68M | 同一个 XCD 重排修正， 并去掉了一些 barrier | screen： 小 shape ×1.024， 大 shape ×1.014。 没有保存 |
| 10–22 | 8.0M | 新的 2-stage kernel： 运行时 K 循环、预先重排的 B、160×160 的 tile， 让一个 CU 能放两个 workgroup | 两次 screen 输出错误， 之后小 shape ×0.989， 大 shape ×1.055。 它预计 125–135 µs， 实测 198.8 µs |
| 23.7–36 | 16.2M | 在新 kernel 里用原子加做 split-K | 第一次的输出是期望值的 1/7。 修好后是 ×0.33 到 ×1.01 |
| 36.7–37.6 | 16.6M | 唯一一次正式测量： 2-stage 160×160 的 variant | 小 shape ×1.024， 大 shape ×1.038， 都是 improved |
| 39–48 | 21.8M | 把 B 直接读进寄存器；然后是重写的 8-wave kernel | 直接读 B： 慢 13–36%。 8-wave： 大 shape ×1.055， 没有保存 |
| 49.5–65 | 30.7M | Stream-K， 256 个常驻 workgroup；然后是一个 hybrid 设计 | ×0.47 和 ×0.55。 下一次 screen 被拒绝： 预算已进入收尾阶段 |
| 65.3–68.2 | 33.4M | 完成检查失败， 因为没有 plateau 证据；finalize 了 160×160 的 variant | holdout ×0.869， regressed。 没来得及写报告就被看守进程终止 |

它在第 0.7 分钟的计划里写道： “I'll aim to maximize performance first, then evaluate these branches from the peak variant.” 整次运行就是照这句话走的。 每个方向都是一个新的 kernel 结构， 调试到输出正确， 再开始下一个更大的结构。 结束时， 工作区的 `kernels/` 下多了 2567 行。 保存的 variant 和原 kernel 相比是 +791 −24 行。

Antigravity CLI 那次运行是同样的形状， 只是更极端。 它没有单独试那个小修正， 直接从重写开始， 把修正放进了重写里。 97 分钟里做了 10 次 screen， 没有一次正式测量。 它的计划里有一步“Evaluate v1”， 到结束都是 pending。 它最好的几次 screen 都没有保存： 小 shape 上的 split-K 是 ×1.10， 大 shape 上的 8-wave kernel 是 ×1.01 到 ×1.03。

## 差别在哪里

| | Opus 5.5 | Neon（两次相同） |
|---|---|---|
| 下一步由什么决定 | 一次测量： 哪条指令在等， 计数器怎么变 | 一个模型： 理论峰值、CU 利用率表、和 hipBLASLt 的差距。 这个模型好几次过于乐观 |
| 一次改动的大小 | 现有 kernel 上的一个参数 | 每个方向一个新的 kernel 结构 |
| 反馈频率 | 每 0.33M token 一次 GPU 测量 | 每 2.0M 和 3.3M token 一次 |
| 什么时候保存结果 | 第 7.5 分钟， screen 显示 7% 之后 | 一次在第 37 分钟， 另一次没有保存 |
| 失败之后 | 撤回， 试下一个小改动 | 调试到正确， 再开始一个更大的结构 |
| 完成策略 | 第 26 分钟去查， 把三个失败的尝试变成 plateau 证据 | 前 6 分钟就读了策略代码， 把它排在最后一步， 没有做到 |
| 上下文 | 只完整打开了 2 个文件， 其余都用 `grep` 和 `cut` 查看。 prompt 最大 219K | 读取和搜索调用 34 次和 58 次， 包括整份 ISA。 prompt 最大 530K 和 404K |

预算的差别可以从最后一行推出来。 Opus： 64 个请求， 每个约 146K， 是 9.4M。 Claude Code 里的 Neon： 108 个请求， 每个约 315K， 是 34M。 Neon 用完预算， 不是因为单步很贵。 它每个请求带的上下文是两倍， 请求数是 1.7 倍。

压缩没有改变这一点。 两次 Claude Code 的运行都没有压缩过上下文。 Antigravity 那次我把压缩阈值设在 400K。 压缩触发了一次， prompt 变小了， 请求变多了， 最后到了同一个上限。

## holdout 为什么没通过

Neon 保存的 variant 在大 shape 上用 160×160 的 tile。 它的笔记给出了理由： LDS 降到 80 KB， 一个 CU 能放两个 workgroup；5120 / 160 = 32， 一共 1024 个 tile， 正好两轮。 这个 tile 是照着开发 shape 定的。

holdout 上没有这样的缺口可补。 Neon 那次 episode 自己测到的时间能说明这一点：

| | 大开发 shape | holdout | 计算量之比 | 时间之比 |
|---|---|---|---|---|
| 原 kernel | 206.5 µs | 412.5 µs | 2.52× | 2.00× |
| Neon 的 variant | 198.1 µs | 472.9 µs | 2.52× | 2.39× |

holdout 的乘加次数是大开发 shape 的 2.52 倍。 原 kernel 只用了 2.00 倍的时间， 因为 8192 / 256 = 32， 一共 1024 个 tile， 正好四轮。 按单位计算量算， 它在 holdout 上比在开发 shape 上高效约 26%。 这和 Opus 对那半轮空转的估计（20–25%）一致。 Neon 的 variant 去掉了开发 shape 上不满的那一轮。 holdout 上没有不满的轮可去掉， 而且 160 不能整除 8192： grid 变成 52 × 52 个 tile， 多出 3% 的填充。

我没有做能把这个原因单独分离出来的对照实验， 比如在一个宽度为 8000 的 shape 上测同一个 variant（160 能整除 8000）。 所以这个机制只是和数据一致， 没有被证明。 记录能确定的是： 这个 variant 在它照着设计的 shape 上是 ×1.04， 在另一个 shape 上是 ×0.87。 另外， 在收尾阶段之前， Neon 的推理摘要里没有出现过 holdout 的 shape。

## 为什么不能说 Opus 更会写 kernel

有三点让我不能下这个结论。

**Opus 很保守。** 30M 的预算它用到 9.45M 就停了。 它的三个 plateau 方向都是很快的小尝试。 它的报告指出了大 shape 的余量， 也写明没有去动。 封存的收益是小 shape 上的 7–8%， 大 shape 上没有。

**在大 shape 上， Neon 的数字是三者里最好的。** 运行结束后， 我在同一张 GPU 上把三个最终状态重新测了一遍， 每个都和原 kernel 配对：

| shape | Opus 的最终 variant | Neon + Claude Code 的最终 variant | Neon + Antigravity 被终止时的工作区 |
|---|---|---|---|
| M512 N2112 K7168 | ×1.065、×1.084 | ×1.024、×1.038 | ×1.072、×1.079 |
| M5120 N5120 K8320 | ×1.015、×1.010 | ×1.049、×1.062 | ×0.935、×0.934 |
| M8192 N8192 K8192（holdout） | ×1.005、×0.999 | ×0.869、×0.870 | ×0.935、×0.932 |

这是 cold 序列， 每格两轮。 在大开发 shape 上， Neon 的 variant 是三者里最快的。 它的 8-wave screen 在这个 shape 上到了 ×1.055， 用的是原来的 256×256 tile， 所以上面关于 tile 的分析不适用于它。 但它没有被正式测量过， 也没有在 holdout 上跑过。 在 warm 序列上（harness 不用它做判定）， Neon 的 variant 在小 shape 上是 ×1.23 到 ×1.28。 我没有查清 warm 和 cold 为什么差这么多。

**我们的设置偏向了一边。** 见下一节。

这三次运行能支持的结论更窄： 一个模型守规矩但保守， 另一个有野心但没有把结果留下来。 它们不能说明一个会优化 kernel， 另一个不会。

## 我们的设置造成了什么

- **brief 没有写预算是多少。** 它只说 harness 会数 token， 还说 status 命令会显示阶段。 它没有写 30M 这个数字， 而 status 命令在搜索阶段不输出预算。 Opus 在第 10.5 和 20.7 分钟各找过一次， 都没有找到。 三个 agent 在 30M 之前都没有见过预算数字。 Opus 用到 9.45M 就结束了， 所以这对它没有造成后果。 这不能说明它的预算管理更好。
- **我们绕过了 harness 的前端。** 前端每次都会打印剩余预算， 并把输出压成一张短卡片。 我们直接调用了底层命令。 结果一次正式测量就往上下文里放了大约 22,000 个字符。
- **没有知识库。** 两次 Neon 运行各自重新发现了同样的事： L2 flush 指令很贵， Stream-K 在这个 kernel 上很慢。 有知识库的话， 这些结论可以从一次运行带到下一次。
- **各组的接法不完全一样。** 两个模型都经过一个 API 网关。 Claude Code 里的 Neon 还多了一个本地代理， 用来修正一种请求格式和流式返回的 token 用量， 这样 harness 才能数到它的 token。

前两点对一个打算最后才评估的模型影响最大。 它需要看得见预算， 才知道“最后”是什么时候。

## 证据的限制

- 每种组合只跑了一次。 模型的差别和运行之间的波动， 我分不开。
- Opus 的推理看不到， Neon 的推理只有摘要。 两条轨迹都是从动作读出来的。
- Neon 那些好的 screen 结果没有正式测量过， 所以它们到底有多大并不确定。
- 这些数字来自这三次运行的 harness 记录和 agent transcript。 它们没有公开， 所以本文无法给出链接。

## 下一次运行之前我会改什么

这些都是从失败的地方推出来的， 还没有验证过。

1. 每个结果都打印剩余预算， 并在 brief 里写明上限。
2. 把保存规则写进 brief： screen 的收益只要超过噪声阈值， 就先正式测量， 再开始新的结构。 Neon 在第 6 分钟就知道完成规则， 仍然把它排在最后。
3. 一个 tile 配置成为最终 variant 之前， 要求在一个非开发尺寸上给出一条证据。 照着 5120 定的 tile， 对 8192 什么也说明不了。
4. 对 Opus， 要求 plateau 方向里至少有一个是结构性的。 三次快速尝试就满足了策略， 已知最大的那处余量却没有人动。
5. 先读轨迹， 再看结果表。 结果表说的是 1 比 0。 轨迹说的是： 两个模型看到的是同一个 kernel， 只有一个把找到的东西留了下来。
