# Agent 调度中的抢占成本与缓存管理相关工作

整理日期：2026-11-30。供课程报告写作参考，覆盖抢占决策、KV 恢复、多级缓存驱逐和任务推进收益。
论文机制、我们的实验观察和待验证的方案分别说明；预印本按下文指定版本引用。

## 1 研究问题与结论

长上下文 agent 的执行状态包括 prompt 和已经生成的历史 token 对应的 KV。
调度器改变执行顺序，也会改变这些 KV 的驻留位置、存活时间和恢复开销。
因此，更高优先级的请求到来时，立即抢占当前请求未必能降低整个系统的完成时间。

已有研究已经考虑剩余长度、缓存占用、重计算、CPU 回载、分层存储和成本收益权衡。
**不能把“现有工作只看 GPU prefix，尚无人考虑 DRAM 取回或驱逐”作为报告结论。**
例如 Stream2LLM 比较重算和交换成本，CachedAttention 管理 DRAM/SSD 层次，
TOPAS 联合评估任务推进、prefix 搬运和抢占成本。具体机制与引用见第 3、4 节。

我们可以进一步检验的问题是：

> 在长上下文、多轮 agent workload 中，能否结合 GPU/DRAM 当前可用 KV、有限容量下的
> 驱逐风险、预计恢复时机，以及任务推进收益，决定现在是否抢占、抢占谁和何时恢复？

这是候选研究问题。它与已有方法的差异及实际收益需要对照验证，尚不能宣称首次解决。

## 2 需要区分的决策与信息

### 调度决策

| 决策 | 要回答的问题 |
| --- | --- |
| 是否抢占 | 等待请求提前执行的收益，是否覆盖被抢占请求和其他请求承担的额外代价？ |
| 抢占谁 | 哪个请求能释放足够的实际物理空间，同时造成较低恢复和延迟成本？ |
| 如何保留状态 | 保留 GPU KV、写入 DRAM/其他层、丢弃后重算，还是组合使用？ |
| 何时恢复 | 何时有足够空间接纳，恢复后能否产生足够的新输出来摊薄开销？ |
| 工具等待期间保留多久 | 为下一轮保留缓存的收益，是否值得占用当前有限的存储容量？ |

请求抢占、GPU 块内容被覆盖、DRAM 副本被驱逐是不同事件。
释放 GPU 块的占用后，块中的 KV 仍可能通过 prefix cache 复用，直到其空间被重新使用。
不能把“发生一次抢占”直接换算为“重算整个上下文一次”。

### 信息的作用

| 信息 | 主要用途 | 容易混淆之处 |
| --- | --- | --- |
| GPU 可用 prefix 及长度 | 估计接纳或恢复时可直接复用的工作 | 当前命中不等于等待后仍会命中 |
| 当前 KV 数量与共享块引用 | 估计释放空间和恢复负担 | 逻辑上下文大小不等于独占、可释放的物理大小 |
| 已获服务时间 | MLFQ/PLAS 的优先级信号 | 不等于已知剩余运行时间 |
| 预计剩余生成长度 | 判断是否接近完成、继续运行能多快释放空间 | 不能代替已有状态的恢复成本 |
| DRAM 可用副本及写入状态 | 区分回载、等待写入和重算 | 当前存在副本不保证未来恢复时仍存在 |
| 容量、替换策略、等待期间的访问 | 估计恢复前的 KV 存活概率 | 满容量不代表所有待恢复请求都无法命中 |
| 工作流进度和依赖 | 估计请求提前执行对任务完成的收益 | 一个请求推进，不一定缩短 DAG 的关键路径 |

## 3 与抢占成本最相关的工作

### TOPAS

**TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving**。
Ni 等，预印本 `arXiv:2608.25523v1`，2026-08-26。

TOPAS 联合选择驻留的 agent prefix 和执行请求，以任务剩余路径缩短为收益，扣除 prefix
搬运、抢占重算和撤销先前接纳收益的代价，再计入近期 prefix 复用价值。
实现基于 SGLang，使用已知工作流 DAG 和角色共享的静态 prefix。
这是与“任务推进收益减去切换成本”直接相关的工作。[论文 §III–IV](https://arxiv.org/html/2608.25523v1)

**对本项目的启发：** 必须把 TOPAS 作为联合成本收益方法讨论。我们可检验动态增长的
session 历史、有限 DRAM 副本存活和实际部分命中怎样改变决策，不能只以“加入搬运成本”区分。
迁移其公式前，还需核对恢复执行方式与我们的 vLLM 重建路径是否一致。

### INFERMAX 与 SRF

**Saving GPU Hours in LLM Inference System Development and Online Workloads with Simulation
and DBMS-Inspired Cache Replacement Policies**。Kim 等，预印本 `arXiv:2411.07447v5`，2026-07-05。
早期版本标题为 *The Effect of Scheduling and Preemption on the Efficiency of LLM Inference Serving*，
首次发布于 2024 年；引用 v5 内容时应使用更新后的标题与作者表。

该工作用成本模型、仿真和小规模最优调度分析研究何时抢占划算，并提出 SRF：
内存不足时优先抢占当前 KV 较少的请求，以降低恢复开销。
这里的 short 指已有上下文/KV 较短，不是预计剩余输出较短。
其分析说明恢复昂贵时避免抢占可能更好，结论依赖具体模型和资源条件。
[论文 §7–8](https://arxiv.org/html/2411.07447v5)

**对本项目的启发：** “优先抢占 KV 少的请求”应当作为简单对照。
它也可能一次释放空间太少、需要抢占更多请求，因此应同时记录实际释放块数和恢复代价。

### TRAIL

**Don’t Stop Me Now: Embedding Based Scheduling for LLMs**。
Shahout 等，ICLR 2025。

TRAIL 利用中间层 embedding 预测输出长度，并在预测剩余时间调度中限制抢占：
给定预测长度 r，只在前约 c×r 个生成迭代内允许抢占，之后保护请求。
它以执行阶段近似 KV 增长和中断负担；其理论队列模型并不直接建模多级缓存。
[论文 §3.3–4](https://proceedings.iclr.cc/paper_files/paper/2025/file/9eb8b5ccb0de594a16548f7c058fdadf-Paper-Conference.pdf)

**对本项目的启发：** 长历史 agent 的一个新 round 刚开始 decode，就可能拥有很大的 KV，
因而“早期抢占便宜”需要重新验证。固定阶段限制可作为实际缓存状态模型的对照。

### BidKV

**BidKV: Utility-Guided Preemption Scheduling for KV-Pressure LLM Serving**。
Chen 等，SC 2026。

BidKV 按“可释放 KV 容量 / 估计中断代价”选择被抢占者，并复用框架原生回收路径。
它直接考虑释放空间和扰动的取舍；公开代码把代价称为代理估计，不能视为精确的 DRAM
恢复时间模型。[会议介绍](https://sc26.conference-program.com/presentation/?id=pap1108&sess=sess210)、
[官方代码](https://github.com/CGCL-codes/BidKV)

**对本项目的启发：** 可比较 KV 大小、简单扰动代理和实际恢复成本估计的效果。
代码里的 victim-selection 接口可供设计参考；移植到本项目版本仍需检查接口兼容性。

### Stint

**Making Preemption Productive in Long-Output LLM Serving**。
Shi 等，预印本 `arXiv:2611.20106v1`，2026-11-15。

Stint 结合剩余长度引导的 victim selection、CPU 快照、批量传输和按等待年龄恢复，
并保护恢复后的新输出阶段。它明确说明计算与传输成本模型用于说明保留 KV 的动机，
不是在线阈值规则；CPU 快照分配成功就 offload，失败则重算。
[论文 §4.2–5.3](https://arxiv.org/html/2611.20106v1)

**对本项目的启发：** 只降低一次回载的代价还不够，还需防止恢复后立即再次被抢占。
我们已有“恢复并推进后才允许再次策略抢占”的保护，但尚未按预计恢复成本设置保护区间。

### Stream2LLM

**Stream2LLM: Overlap Context Streaming and Prefill for Reduced Time-to-First-Token**。
Bachkaniwala 等，2026，按预印本 `arXiv:2604.16395v3` 引用。

Stream2LLM 用硬件 profiling 建立重算和 GPU–CPU 交换的延迟模型，抢占时选择预计更便宜的
恢复方式；被抢占者由对应调度策略的优先级决定。
它证明“比较重算与 DRAM 传输”已有具体实现，但这与决定是否为优先级变化而抢占不同。
[论文 §4.3–4.4](https://arxiv.org/html/2604.16395v3)

**对本项目的启发：** 取回代价要由本机实测标定。静态字节数/带宽估计还应检验部分命中、
传输并发及计算重叠；不能把“增加 DRAM 回载成本”作为独立创新。

## 4 与 agent 跨轮缓存和多级驱逐相关的工作

### InferCept

**InferCept: Efficient Intercept Support for Augmented Large Language Model Inference**。
Abhyankar 等，ICML 2024。

InferCept 面向工具等外部交互造成的暂停，比较保留 GPU KV、丢弃后重算和 CPU 交换造成的
资源浪费，并结合 chunked recompute 与交换流水线。它较早就对 agent 式暂停中的
计算、内存和数据搬运进行了建模。[会议论文](https://proceedings.mlr.press/v235/abhyankar24a.html)、
[作者的机制说明](https://mlsys.wuklab.io/posts/infercept/)

**对本项目的启发：** 工具导致的暂停和调度器主动打断是不同触发条件；前者的缓存决策模型
可以借鉴，但不能直接等同于后者的收益模型。

### Continuum

**Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live**。
Li 等，首次发布于 2025 年；此处按预印本 `arXiv:2511.02230v7`，2026-09-08 引用。
该版本正文名称拼作 Continnum，arXiv 条目保留 Continuum。

它在工具等待期间选择 GPU KV 的保留期限 TTL，权衡下一轮避免重算/回载与重新排队的收益，
以及占用 GPU 内存的成本，并使用工具耗时分布处理不确定性。
它与有限缓存下的跨轮恢复高度相关，但主要控制一轮结束后的保留时间。
[论文 §4](https://arxiv.org/html/2511.02230v7)

**对本项目的启发：** 收益不能只算省下的传输，还应考虑下一轮重新接纳的等待时间。
比较 TTL 和执行中抢占时，需要明确两种机制各自改变哪些决策。

### CachedAttention

**Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention**。
Gao 等，USENIX ATC 2024。

CachedAttention 使用包含 DRAM 和 SSD 的分层 KV 存储，并采用调度器感知的获取与驱逐，
结合预加载和异步保存减少访问慢层的开销。它已比较不同存储容量下的替换策略。
因此，“多级存储代价或 DRAM/SSD 驱逐无人研究”是不成立的。
[论文 §3、§4.3.3](https://www.usenix.org/system/files/atc24-gao-bin-cost.pdf)

**对本项目的启发：** 更具体的问题是层级缓存的替换行为如何反馈到一次主动抢占的收益和
恢复概率，而不是仅仅增加一个存储层。

### KVFlow

**KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows**。
Pan 等，2025，`arXiv:2507.07400`；此处作为预印本引用。

KVFlow 根据 Agent Step Graph 估计 agent 距离下一次执行还有多少步，用于缓存驱逐和
CPU 到 GPU 的预取。它将未来复用需求纳入缓存决策，说明缓存的最近访问时间并非唯一信号。
[论文](https://arxiv.org/abs/2507.07400)

**对本项目的启发：** 恢复前的 KV 存活取决于替换策略和复用时机。
工作流图已知的方法与运行中轮数、工具耗时未知的 session，应分别讨论。

### Penelope

**Rethinking KV Cache Eviction for Agentic LLM Serving**。
Fan 等，预印本 `arXiv:2611.00391v1`，2026-10-30。

Penelope 保留共享前缀，在其后的历史中优先移除较早片段、保留后缀，并联合 GPU–CPU
缓存管理与缺失段重计算。它考虑因果注意力下不同位置的重算成本差异。
[论文 §2–3](https://arxiv.org/html/2611.00391v1)

**对本项目的启发：** 丢失 token 数相同，恢复时间未必相同。
这种分段恢复依赖执行路径支持，不能假设现有连续 prefix lookup 能直接利用任意保留后缀。

### UniBoost 与 MemGuard

**Beyond Prediction: Tail-Aware Scheduling for LLM Inference**。
2026，预印本 `arXiv:2606.18431v1`。

其中 MemGuard 通过几何进度分档和最小有效执行区间限制切换，用于摊薄 KV 搬运成本。
因此，“恢复后给请求一定保护时间”本身也已有相关设计。
[论文 §3.3](https://arxiv.org/html/2606.18431v1)

**对本项目的启发：** 新模型应与固定保护时间、几何分档保护比较，确认收益来自缓存状态
信息，而非单纯减少抢占次数。

## 5 与我们现有基线的关系

FastServe 的 skip-join MLFQ 利用 prefill 代价设置入队位置，并配合主动 KV 管理，
不是完全忽略内存开销。Agentix 的 PLAS 基于 program 已获服务时间，完整系统也包含
降低切换频率和改善 swap 的优化。
[FastServe，NSDI 2026](https://www.usenix.org/system/files/nsdi26-wu-bingyang.pdf)、
[Agentix，NSDI 2026](https://www.usenix.org/system/files/nsdi26-luo.pdf)

本项目是在同一个 vLLM 后端中实现策略改编，未复现两篇论文的完整内存管理和传输系统。
应把观测结论限定为本项目的 workload、实现和参数，避免写成对原系统的普遍否定。
MLFQ/PLAS 的已获服务信号、oracle SRPT 的未来服务信息和 KV 恢复成本是不同信息。

### 原论文是否测过 switching overhead，怎样用于调度

**测量与优化过，不能写成“忽略抢占成本”。** Agentix §6.5（正式PDF第13页，
印刷页2454）的Fig.17报告Execution/Scheduler/Swap/Wait时间拆分；Fig.18报告swap
操作数、累计swap时间和性能。Llama3.1-8B上的ShareGPT/LATS消融中，批量传输kernel
最多减少18×操作数、降低3–7×swap时间，吞吐提高1.3×。这些是该消融设置的结果，
不是本项目测量；swap操作数也不等于调度抢占次数。

Agentix §4.2.2/§5通过每N个decode步骤执行一次调度、合并连续KV传输来减少切换频率
和搬运开销。它基于vLLM0.6.1，我们基于0.28.0 native connector；没有移植其完整机制。
正文未充分说明计时API、CPU/GPU同步和重叠归属，不能据此声称精确复现其计时方法。
这些机制说明论文有工程成本控制；Algorithm1没有将各受害者的DRAM副本、驱逐风险和
预测恢复耗时直接写成逐次“抢占收益是否超过代价”的规则。
[Agentix §4–6与Fig.17–18](https://www.usenix.org/system/files/nsdi26-luo.pdf)

FastServe §4.1用prefill profiling设置skip-join、几何时间片与防饥饿；§4.2另有基于
预计下次调度时间的主动KV搬运和计算传输重叠。因而“服务量priority未直接量化每次恢复
成本”和“完整系统完全不管内存成本”是两个不同判断，前者更适合描述待研究问题。
[FastServe §4](https://www.usenix.org/system/files/nsdi26-wu-bingyang.pdf)

## 6 我们已有的数据支持到什么程度

### 相近数量的抢占可以产生不同恢复成本

10-session 容量实验固定 GPU KV 为 48 GiB，使用 prompt+decode offload；每组完成
119 rounds，输出 44,678 tokens，每组重启 server。

| MLFQ 的 DRAM 容量 | 抢占次数 | 累计 DRAM 驱逐量 GiB | DRAM 回载量 GiB | 重算 prompt tokens | 重算本轮生成历史 tokens |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 GiB | 124 | 212.521 | 0 | 124,165 | 2,654 |
| 32 GiB | 137 | 108.188 | 0 | 97,662 | 2,924 |
| 128 GiB | 120 | 0 | 31.734 | 11 | 686 |

来源是 `results/dram-sweep-gpu0-10s-20261129-01/` 下三个 MLFQ cell 的
`telemetry-summary.json`。每个 CPU chunk 为 2 MiB，驱逐量按累计驱逐 chunk 数换算；
同一空间可反复写入和驱逐，因此累计量可以超过容量。
128 GiB 下完成 10 次回载，全部发生在抢占后恢复阶段。

这些观察支持：**抢占次数不足以描述恢复成本；缓存状态与容量值得纳入分析。**
它们尚不能证明：如果当时不抢占，整个系统就一定更快。需要运行替代决策作为对照。

### 需要保留的解释边界

- 重算 prompt/history 是物理重复执行 token 计数，不等于重算占用的独立 GPU 时间。
  前一轮输出在下一轮中属于 prompt；history 列只指当前 call 已生成的历史。
- 累计 GPU/DRAM hit tokens 可多次计入相同位置，不是唯一 token 数或工作集大小。
- 回载为零可能意味着 GPU 已足够命中，也可能意味着 DRAM 缺少可用内容。
  不能单凭零回载判断 DRAM 没用或缓存实现失效。
- 小容量下大量驱逐与较多重算相符，但现有记录不能逐块证明每一次 miss 都由驱逐造成。
- 三档容量运行的调度轨迹并非逐事件一致；现有单次运行不构成精确的因果分解。
- 10 sessions 是从 32 sessions 中再次筛选、分层抽样得到的子集，限制最大 round 数为 32，
  未保留原 workload 最深的 sessions。它包含长上下文，但不能代表全部 agent 分布。
- 本机目前只测了 GPU+DRAM。SSD、远端存储的收益和代价属于后续研究范围。

原始 `results/` 被 Git 忽略；2026-11-30的归档已包含全部九组。
离线可直接查看 [容量汇总CSV](artifacts/readable/dram-sweep/sweep-comparison.csv)
与各cell的telemetry/call-costs；逐事件日志可按 [REPORT §15](REPORT.md#15-github-数据快照恢复与清理)
恢复。32-session两模式的完整结果见 [REPORT §9–11](REPORT.md#9-完整-prompt-only-结果)，
机制讨论、阈值与候选消融见 [DISCUSSION.md](DISCUSSION.md)。

## 7 更精确模型的候选组成

本节是待验证的建模方案，不是已经实现的算法，也不是上述任一论文的公式。

### 从当前命中转向恢复时的可用状态

对于在时刻 t 被抢占、预计在 t_r 恢复的请求 i，可考虑：

$$
\widehat C_{\mathrm{restore},i}
=\mathbb E\left[C\left(X_i(t_r),\ L_i,\ \text{batch/load at }t_r\right)
\mid X(t),\ \text{candidate action},\ \text{cache policy}\right].
$$

X 包含各层有效块、共享引用、未完成传输等状态；L 是已经计算过的上下文与生成历史。
候选抢占动作会改变后续执行和缓存访问，因此恢复概率应当与动作及驱逐策略一起估计。
同一个请求可一部分 GPU 命中、一部分 DRAM 回载、另一部分重算，不能强行分成三个互斥的
“整请求命中”类别。

| 模型项 | 可观测或近似的输入 | 需要避免的问题 |
| --- | --- | --- |
| 恢复前的存活概率 | LRU 位置、容量压力、预计等待期间的缓存插入与访问、共享引用 | 把当前副本存在视为未来必然命中 |
| 增量 store | 已有 DRAM 副本、未写入的有效块、写入排队情况 | 重复计入已完成的后台 store |
| 各层 load | 实际缺失字节、传输大小与带宽、并发传输 | 将各层容量简单相加，忽略重复副本 |
| 重计算 | 缺失区间、已有前缀长度、模型、本机 prefill profiling、batch | 把所有 token 的成本都当成同一常数 |
| 可隐藏的开销 | 计算与传输重叠、异步执行依赖 | 直接把所有传输时长相加为 wall-time 损失 |
| 对其他请求的影响 | 写入引发的其他 KV 驱逐、恢复占用的计算和传输资源 | 只估计被抢占请求自己的延迟 |

驱逐策略本身也可以成为决策变量，但课程项目宜先固定一种策略，只估计其影响；
否则同时更改调度、驱逐和传输，很难解释收益来源。

### 将恢复代价与任务推进收益放在相同目标下

“任务推进多少”可以具体化为预计减少多少加权 session 完成时间。
对于 DAG，提前执行非关键分支可能不缩短任务完成时间；对于本项目的串行 session，
本轮结束能释放下一轮，但后续 round 数和工具耗时在线不可预知。

可比较两个动作：继续当前 batch 一段时间，或抢占并接纳等待请求。
如果用一个便宜的收益近似加上成本修正，收益和成本都应换算到同一完成时间目标中。
如果直接预测两种动作的完整 JCT，则恢复开销应已包含在预测中，不能再重复扣除。

TTFT、mean/P95 JCT、吞吐和公平性可能给出不同选择，需要先指定主要优化目标。
不能将 priority 数值、token 推进量和传输秒数未经归一直接相减。
防饥饿和最大等待限制仍需保留，避免大 KV 请求因恢复昂贵而长期独占执行位置。

## 8 后续验证与报告写法

### 有限规模下的对照

1. 以现有 PLAS 为基础，加入固定最短运行/保护时间，测量仅减少切换能获得多少收益。
2. 加入 KV 大小或 SRF 风格的简单成本代理，与真实缓存状态估计比较。
3. 加入当前 GPU/DRAM 部分命中估计，再加入有限容量下的存活风险，分别做消融。
4. 保持 workload、容量、后端和传输实现相同，每组独立重启 server；重复运行评估波动。

不必先复现所有完整系统。若只实现论文的规则或简化变体，应标明“受某方法启发的基线”，
避免把效果归给未经完整复现的原系统。

成本模型本身还需要验证预测误差和决策价值：哪些被阻止的抢占确实避免了昂贵恢复，
哪些延迟抢占损害了短任务，实际 JCT 改善是否来自更大 batch 或不同的缓存命中。
更精确的模型也有运行成本，应记录每次决策耗时，并优先复用已有计数，避免为了估计成本
引入 GPU 同步或高频全量缓存扫描。缓存状态探测应避免意外更新 LRU 或改变驻留状态。
在线策略不能读取 trace 未来 round 数或固定输出长度作为剩余服务的真值；
这些信息只可用于单独标明的 oracle 对照。

### 可用于报告的定位表述

> 已有 LLM serving 研究分别探索了剩余长度预测、限制抢占、恢复成本代理、
> 分层 KV 管理，以及工作流推进与 prefix 驻留的联合优化。我们的实验进一步显示，
> 相近的抢占次数在不同 DRAM 容量下可以产生显著不同的恢复行为。
> 因此，我们关注长上下文 agent 中缓存驻留、替换行为与主动抢占决策的耦合，
> 并提出结合实际命中状态和恢复风险进行成本收益比较的研究方向。

若尚未完成新策略实验，应使用“提出方向、计划验证”，不能写成已经提高性能。
若完成实验，应报告具体配置、相对基线、指标和重复次数，避免宣称所有 agent workload 都受益。

### 阅读与引用顺序

- 成本收益联合决策：先读 TOPAS §III–IV，再读 SRF §7。
- 低成本抢占限制：TRAIL §3.3、MemGuard §3.3。
- 运行中请求恢复：BidKV 与 Stint §5.3。
- 工具等待和跨轮连续性：InferCept、Continuum §4。
- 多级存储与替换：Stream2LLM §4.3、CachedAttention、KVFlow、Penelope。

会议论文按正式会议条目引用；预印本记录 arXiv 编号和使用的版本。
现有 `references.bib` 已包含 FastServe、Agentix 等基线，本文件新增工作的引用信息需在正式
报告采用时补入。不要将 SRF 的 2026 年内容标成 2024 年初版，也不要根据排版模板认定
预印本已经被相应会议录用。
