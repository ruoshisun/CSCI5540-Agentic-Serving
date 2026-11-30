# Agentic Serving：实验设置、结果与复现总报告

**整理日期：2026-11-30，UTC+8。** 最新数据快照采集于 **13:16:15–13:16:19**
（UTC 为 05:16）。prompt-only、prompt+decode 和 DRAM 容量实验均已完整结束。
本报告区分完整结果、诊断性小实验与尚未验证的机制解释。
它替代早期的 workload、dry-run、调度实现及两份 offload 实验说明；旧文档原文已压缩归档。
`main.tex` / `main.pdf` 是原始 proposal，保留作为研究计划，当前实际实现以本报告和运行记录为准。

## 1. 已经得到的主要结果

1. **prompt-only CPU offload 条件下，五种策略均完成 32 sessions / 659 rounds，输出共
   347,717 tokens。** 汇总目录为 `overnight-gpu0-20261127-09`。其中 profile、FCFS、MLFQ
   来自此前完成且校验过的运行，不是五个策略同时重新执行。
2. FCFS 总重放耗时 74.01 分钟；MLFQ 97.50 分钟；修正防饥饿后的 PLAS 81.05 分钟。
   PLAS 的 median JCT 和 TTFT 更低，但 mean/P95 JCT、总耗时和吞吐没有优于 FCFS。
3. Session SRPT 的 mean JCT 为 15.67 分钟、median 为 5.66 分钟，明显改善 session
   完成速度；它依赖完整未来信息，是参考策略，不是可直接部署的在线算法或理论下界。
4. **prompt+decode offload 下，PLAS 的 mean JCT 为 22.61 分钟，优于 FCFS 的
   28.98 分钟（−21.99%）；wall 为 70.87 vs 78.44 分钟（−9.66%）。** MLFQ 的
   mean JCT 为 38.20 分钟，仍最慢。每策略均完成 32/659；详见第 11 节。
5. 恢复成本不可忽略：prompt+decode 下 MLFQ/PLAS 分别有 **1,761/422 次总抢占**、
   **12.03M/1.18M 重算 prompt tokens**、**3,900.62/558.26 GiB DRAM reads**。
   FCFS 在这些运行中无抢占，但仍有 524.80 GiB 常规 DRAM reads。
6. **10-session / 119-round、8/32/128 GiB DRAM 的九组均已完成。** MLFQ 抢占次数
   相近（124/137/120），但重算 prompt 从 124,165/97,662 降至 11；128 GiB 时发生
   31.73 GiB 回载。说明抢占次数不足以预测恢复成本，容量和可用副本也很重要。

这些单次运行支持：**session-aware 优先级能否获益，要看它改变了哪些执行与缓存行为**。
它们没有单独证明某一个成本项造成全部性能变化，也不构成原论文完整系统的复现结论。

直接浏览完整结果：[汇总 CSV](artifacts/readable/analysis/summary.csv)、
[证据 JSON](artifacts/readable/analysis/evidence.json)、
[传输统计](artifacts/readable/analysis/transfer-costs.json)。原始数据的校验和恢复方法见第 15 节。
新增结果：[prompt+decode](artifacts/readable/prompt-and-decode/)、
[九组容量总表](artifacts/readable/dram-sweep/sweep-comparison.csv)、
[课堂展示图与数据](presentation/README.md)、[讨论与后续方向](DISCUSSION.md)。

![五策略完整结果概览](artifacts/readable/analysis/summary.png)

## 2. 研究范围与论文关系

研究对象是一个 logical vLLM engine 内部的调度：session 由串行依赖的 LLM calls 构成，
每轮完成后等待 tool，再释放下一轮。比较 request-local FCFS/MLFQ、session-aware PLAS
及两种 oracle SRPT。不研究跨 engine 路由、并行 agent DAG、ATLAS 或跨机器 KV 迁移。

MLFQ 使用 FastServe 风格的多级反馈和 prefill skip-join；PLAS 来自
[Agentix，NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/luo)。本项目是在
同一 vLLM 后端上的算法改编，未复现论文完整的缓存、swap kernels、多步执行和路由系统。
Agentix 的总体系统加速不能直接当作“任意 agent trace 上 PLAS 必定优于 FCFS”的保证。

本报告的性能数字来自本机实验；机制解释中尚未被单独干预验证的部分明确作为推断。

## 3. 硬件、软件、模型和统一引擎设置

| 项目 | 完整实验实际设置 |
| --- | --- |
| GPU | NVIDIA A800-SXM4-80GB；只用 GPU0，显存总量 81,920 MiB |
| 并行 | TP=1、PP=1、DP=1，一个 logical engine |
| 驱动 | 570.172.08；`nvidia-smi` 报告 CUDA 12.8 |
| Python / PyTorch | Python 3.12.14；PyTorch 2.13.0+cu129；驱动标示与 wheel 构建版本分别记录 |
| vLLM | editable 0.28.0；基础 commit `2cf0a6915ce544dc493a0990f2ea38d81601128a` |
| 模型 | `meta-llama/Llama-3.1-8B-Instruct` |
| 模型 revision | `0e9e39f249a16976918f6564b8830bc894c89659` |
| dtype / KV dtype | bfloat16 / auto，对此模型使用 BF16 KV |
| 最大上下文 | 131,072 tokens，要求 prompt + 目标输出不超限 |
| GPU KV | 固定 48 GiB，即 393,216 token slots |
| DRAM KV | 固定 64 GiB，native CPU `OffloadingConnector`，`kv_both`，LRU |
| KV block | 16 tokens；单个 CPU offload chunk 为 16 tokens、2 MiB |
| 最大 running requests | 4 |
| batch token budget | 4,096 |
| long prefill chunk threshold | 2,048 |
| Chunked prefill / prefix caching | 均开启 |
| 执行模式 | `--enforce-eager`，禁用 CUDA graphs/编译；`--no-async-scheduling` |
| 采样 | temperature=0、seed=0、ignore_eos=true，固定输出长度，返回实际 token IDs |
| sampler | 禁用 FlashInfer sampler；不是禁用全部 FlashAttention/FlashInfer 算子 |
| 服务接口 | 本机 OpenAI-compatible `/v1/completions`，端口 18080，流式 SSE |
| 不启用 | speculative decoding、LoRA、多模态、structured output、resumable requests |
| 独立性 | 每个 policy/cell 重启 server，清空 GPU/CPU KV 与策略状态 |

模型有 32 层、8 个 KV heads、head dimension 128，BF16 每 token KV 为
`2 × 32 × 8 × 128 × 2 = 131072 bytes = 128 KiB`。因此 128K 上下文约占 16 GiB KV；
48 GiB GPU KV、64 GiB DRAM KV 分别约为 393K、524K tokens 的容量，不能把 32 个
session 的全部历史同时放下。CPU/GPU 中同一前缀还可能有副本，不能简单相加为无重复有效容量。

项目通过 `--scheduler-cls` 加载 `agentic_serving.scheduler`，没有为此改动已有 vLLM
checkout。该 checkout 原本已有 KVSim 修改；其 revision、tracked patch 和 untracked
`kvsim_trace.py` 已另存于 [reproducibility/](reproducibility/)，不能只安装同名 PyPI 版本
就宣称完全相同。依赖清单、模型 config 和历史每次运行的冻结代码均已保存。

## 4. TraceLab 数据、筛选和采样

### 4.1 数据来源与上下文约束

上游：[TraceLab](https://github.com/uw-syfi/TraceLab)，commit
`5c6550b0d08beff983e9159fe2575e7a2334c8c1`，公开数据 release `v0.0.1`。
Claude/Codex CSV 是同一公开数据的 provider 切分，不是两个独立 benchmark。

本项目使用 UW SyFI Lab 在 **2026 年 6 月发布的 v0.0.1**，不能把后续版本的规模
混入本次设置。该版论文报告 4,265 sessions、357,161 LLM calls、432,510 tool calls、
43 位开发者，采集跨 2025 年 9 月至 2026 年 6 月，正文概述约八个月。
LLM calls 与 tool calls 相加约 789K，不应写成 789K 次 LLM 调用；采集跨度也不是
单 GPU 连续执行总时长。来源：[论文](https://arxiv.org/abs/2606.30560v2)、
[v0.0.1 release](https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.1)。

上游 exporter 按复合 session key 生成 4,281 个 replay sessions、357,161 rounds：
Claude 2,692 sessions / 140,338 rounds，Codex 1,589 / 216,823。
与 overview 的 4,265 个 session 不同，是 exporter 的复合标识避免合并同名 session。

| context limit | 每轮 prompt + output 均可容纳的完整 sessions | 这些 sessions 的 rounds |
| ---: | ---: | ---: |
| 32,768 | 956 | 5,637 |
| 65,536 | 2,031 | 24,310 |
| 131,072 | 3,189 | 64,640 |

这些是早期导出/校验记录，原始上游 DuckDB 未复制进本项目。原始全体数据有接近 1M-token
的 prompt，不能直接投入本机 128K 配置。筛选按完整 session 进行，避免丢掉中间轮而破坏依赖链。

### 4.2 32-session 主 workload

构造代码：`scripts/prepare_replay_workload.py`。从 4,281 中排除 1,092 个存在超限轮次的
session，余下 3,189 个候选。按三个维度分层：provider（2）× depth（1–4、5–16、≥17）×
session 内最大单轮 `prompt + output` 占 128K 的比例（≤25%、25–50%、50–75%、75–100%）。
24 个理论层中有 23 个非空。seed=0 打乱层内及层的访问顺序，逐层轮流取，直到 32 个。

| 特征 | 数值 |
| --- | --- |
| sessions / rounds | 32 / 659 |
| provider | Claude 17、Codex 15 |
| depth 分组 | 短 11、中 9、长 12 |
| 每 session 轮数 | 平均 20.59、中位 13、最大 96 |
| 四档 context 分组 | 9 / 9 / 9 / 5 |
| 最大 prompt / prompt+output | 130,105 / 130,511 |
| 全部逻辑 prompt / 目标 output | 32,159,066 / 347,717 tokens |
| prompt 均值 / 中位 | 48,799.80 / 44,062 tokens |
| prefix 均值 / 中位 | 44,105.38 / 38,784 tokens |
| appended input 均值 / 中位 | 4,694.42 / 1,184 tokens |
| output 均值 / 中位 / 最大 | 527.64 / 246 / 10,562 tokens |
| 到达 | 合成 Poisson，0.5 session/s，seed=1；首个 0 秒、最后 93.126 秒 |
| tool wait | 保留导出的工具等待，scale=1；跨 session 累计 3,295.405 秒；单次最大 420.216 秒；不含 human think gaps |
| SHA-256 | `ae289259a7dca3cab59f9a1a5eb17de8ecaad9290adc1bf93a3fb854c59de94a` |

session 只抽样一次，保留每个入选 session 的所有轮次。arrival 不是采集时的全局时间戳：
官方导出 CSV 没有 session arrival，我们额外合成。保留的是 session 内部依赖、长度和导出的工具等待。
有限 cohort 在约 93 秒内到齐，之后继续 drain；它不等同于长时间稳态 Poisson 服务实验。

**等待时间的范围与限制。** 原始 TraceLab 中的用户交互间隔不能等同于本实验的
`tool_wait_after_ms`。固定版本的
[官方导出器](https://github.com/uw-syfi/TraceLab/blob/5c6550b0d08beff983e9159fe2575e7a2334c8c1/artifacts/trace_facts/csv_export/convert.py)
仅汇总非末轮之后各工具的 `tool_wall_latency_ms`，末轮等待置零；CSV 没有导出
human think-time 字段。[重放客户端](agentic_serving/replay.py) 只按这个工具等待值睡眠，
**没有额外重放真人阅读、思考、输入下一条消息的间隔**。因此，“保留所有轮次”不等于
“完整恢复原始 session 时间线”；这来自当前导出与重放流程，并非认为 human gaps 不重要。
省略这些间隔会压缩空闲期，可能改变并发竞争、KV cache 驻留和驱逐行为，影响程度与方向
尚未通过独立实验验证。工具时长相加也不保证等于并行工具的实际墙钟间隔。

**与 BFCLv3 的区别。** BFCLv3 提供预先构造的多轮用户消息、工具定义、初始环境状态及
可执行的工具环境，但其公开多轮输入数据没有实测 tool-wait 或 human-think 时长字段。
有用户轮次不代表记录了真人两次输入之间的时间；工具执行本身可以耗时，也不代表数据集
提供了真实工具延迟分布。官方执行器中的 `latency` 来自模型查询计时，不能用作这两类等待。
依据：[BFCLv3 官方说明](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html)、
[固定版本输入示例](https://github.com/ShishirPatil/gorilla/blob/ea13468/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v3_multi_turn_base.json)、
[官方多轮执行器](https://github.com/ShishirPatil/gorilla/blob/ea13468/berkeley-function-call-leaderboard/bfcl_eval/model_handler/base_handler.py)。
这一区别不单独证明 Agentix 实验如何设置工具延迟；如需比较其延迟设置，仍须核查其具体实验配置。
BFCL 正式论文为 Patil et al., ICML 2025，引用条目见 `references.bib` 的 `patil2025bfcl`。

这是覆盖不同情况的分层样本，**不是按总体比例抽样**。23 个层近似等额，不应把其平均
收益直接称为 TraceLab 总体平均收益。manifest 记录了原 provider、source session ID、
完整 depth、最大上下文和每个 session 的到达时间，CSV/manifest 均随代码提交。

### 4.3 Provider prefix、合成历史和实际缓存

验证器记录 625 次 prefix 小于上一轮完整上下文、2 次 prefix 大于上一轮可见上下文。
上游 `prefix_len` 来自 provider 报告的 cached-input/cache-read token 数；`input_len`
是剩余输入。它不是所有逻辑历史的长度：旧历史也可能以 uncached input 重新计入。
因此，625 次比较不能证明发生 625 次语义 compaction，首轮非零 prefix 也不能据此确定
它来自哪一次先前请求。

客户端将这个 prefix 数解释为合成历史的保留预算：截取已有 token IDs，不足则补齐，
再追加 input。**这是重放规则，不是原始文本逐 token 重建，也不是本机 KV hit 保证。**
公开脱敏数据提供长度、时间等元数据，不提供本实验可直接重放的私人 prompt/tool 文本。

## 5. Trace 重放时实际发生什么

每个 session 是一个闭环异步任务：到达后构造 prompt → HTTP 请求 → 收集实际输出 IDs →
保存上下文 → 等待本轮 tool wait → 截断/补齐下一轮 prefix → 添加 input → 提交下一轮。
同一 session 同时最多一个 active round，不会在前一轮完成前发出后续调用。

prompt 使用确定性的合成 token 流，session 的随机种子由全局 seed 和 session ID 派生。
后续 prefix 带回模型真实生成的输出，而不是任意假造的旧输出。它保留 serving shape，
不重放私人 prompt、真实工具或任务语义。

提交 `/v1/completions` 时使用 token IDs，令 `max_tokens=trace.output_len`、
`ignore_eos=true`、temperature=0；客户端验证实际返回 IDs 数与目标严格相等。
真实执行 Llama 推理，不用 sleep 模拟生成。原模型的 reasoning/output 计数被映射为
目标生成长度，不表示 Llama 复现了原模型的语义或 reasoning 过程。

比如某轮是 prefix=60K、append=1K、output=4K、tool_wait=20 分钟：引擎处理约 61K
prompt 并实际生成 4K token；完成后客户端真的按 scale 睡眠。此时该调用已结束，不占
running slot；GPU cached blocks 可被复用或回收，DRAM 中的 blocks 也受 LRU 管理。
下一轮 ready 后作为新 request 入队；PLAS 仍保留 session 的累计服务，MLFQ 重新估计新轮。
scale=1 时不会把外部 wait 当 GPU 执行，也不会自动快进。当前选中主 workload 的单次
最大 wait 是 7 分钟左右，20 分钟仅是机制示例。隔离 profiling 则显式使用 wait_scale=0。

所有策略接收相同的 trace 长度和时序，但 batch 数值差异可能使 greedy 输出产生分叉，
导致后续实际 prompt 内容不同。日志保存输入/输出 hash；目前没有固定所有策略的实际
decode token 序列，因此不能声称跨策略逐 token 输入完全一致。

客户端以字节解析 SSE，要求 `[DONE]`、完整 token IDs、目标长度和 TTFT，避免把合法
Unicode 分隔符当网络行边界。此修复之前的失败 run 只作诊断证据，不混入完整结果。

### 5.1 一个真实的四轮例子

选中CSV的 `s00026`（课堂示意图的来源）保留全部四轮；原文件round_idx从0开始，
下表改为从1编号。prefix是provider报告的缓存输入量，完整prompt=prefix+input。

| call | prefix tokens | appended input tokens | 完整prompt tokens | 目标output tokens | 完成后tool wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,456 | 11,521 | 14,977 | 843 | 2.015 |
| 2 | 14,720 | 21,997 | 36,717 | 1,143 | 1.838 |
| 3 | 36,224 | 4,839 | 41,063 | 622 | 3.879 |
| 4 | 40,832 | 28,342 | 69,174 | 4,436 | 0 |

例如call1实际生成843 tokens后，客户端等待2.015s再提交call2。call2的36,717 tokens
是完整输入，**不是在14,977之上再增加36,717**。画独立完整call框可标注上述prompt；
若画history/new-input两段，则分别用prefix与input长度，但注明是合成重放的拆分。
下一轮prefix略短于上一轮prompt+output，不能据此说原始语义历史一定被删除；见第4.3节。
第一轮已经非零prefix也不矛盾，它是provider缓存计数，不能由此推断其完整来源。

## 6. 调度算法和固定参数

### 6.1 服务量计时

服务量是 `engine_step_wall_ms`：从 `schedule()` 返回至 `update_from_output()` 开始。
包含模型执行、executor IPC 和部分 host 开销，不是纯 CUDA kernel 时间；不包含策略
排序、前端等待和 tool wait。同 batch 每个参与调用都计完整执行窗口，不除以 batch size。
重计算消耗的时间也记账；所以相加多个调用的 service 会重叠，不能作为 GPU wall time。

| 参数 | 正式对照值 |
| --- | ---: |
| base quantum q | 16.7807424441 ms |
| levels | 16 |
| prefill slope | 0.1728790099 ms/token |
| aging 最小未执行间隔 | 55,312.2872002 ms |
| PLAS 等待/服务阈值 beta | 10 |

q 来自隔离 decode window 中位数；prefill slope 来自总 prefill 时间/处理 token 数。
aging=`max(1000ms, 20q, 2×最长隔离 prefill)`，最长 prefill 为 27,656.14 ms。
`configs/scheduler.json` 是开发默认，**正式结果使用各 run 的 scheduler.json**；不要用默认
q=10ms、slope=0.01ms/token 冒充已经校准的配置。beta=10 是本实验选择，不声称是论文默认。

profiling本身也运行真实模型：逐session隔离执行全部659轮，省略合成arrival与tool wait，
记录每步逻辑prompt/output位置与执行窗口，构建固定service segments。它用于以上参数
校准、两个oracle SRPT的剩余服务查询，以及prompt-only normalized slowdown参考。
它不是对原始Claude/Codex运行时间的复刻，也不是KV传输带宽/逐次恢复成本预测器。
prompt+decode实验复制已校准的在线参数，没有重跑profiling或直接套用旧profile作其oracle。

### 6.2 各策略

| policy | 实际规则 |
| --- | --- |
| FCFS | 原生 FCFS 的排队、batch、KV 分配与内存抢占；增加计时和元数据验证 |
| MLFQ | 初始 level=`clamp(ceil(log2(max(prompt_len×slope/q,1))))`；时间片 `q×2^level`，耗尽则降级；同级按 ticket；新 round 重新初始化 |
| PLAS | 用 session 已完成 calls 的累计服务 S 初始化 level；区间边界为 `q(2^i−1)`；当前 call 消耗时间片后继续降级；保留跨轮服务历史 |
| Request SRPT | 按当前 call 在固定隔离 profile 中的剩余服务排序 |
| Session SRPT | 当前 call 剩余服务 + 同 session 全部未来 calls 的 profile 服务；只排序 ready work |

MLFQ 以完整 prompt 估计 prefill，不假设全部声明 prefix 都会命中。在线策略不读取未来
output 长度来决定优先级；output 目标仅控制 replay。两个 oracle 会使用完整 trace/profile。
SRPT 依逻辑位置推进，chunk 内线性插值；缓存跳过部分 prefill，重计算不使其逻辑进度倒退。
它们没有预测自身带来的缓存逐出/重计算，因此不是完成时间的形式下界。

MLFQ 固定 aging 后提升到 level 0。PLAS 单独累计 session 的模型队列等待与服务，满足
等待/服务 ≥ beta 且未执行时间 ≥ aging 下限时提升；分母至少一个 q。提升重置当前
fairness epoch，不删除真实服务账本。工具等待及执行窗口不算排队等待。这个额外的
最小未执行间隔属于本项目对 native KV 恢复后端的适配，应与论文原算法区别开。

### 6.3 例子

取便于理解的 q=10ms、prefill slope=1ms/token，而非正式校准参数：

- MLFQ：A prompt=5，进 Q0；B prompt=35，进 Q2。A 用完 10ms 进 Q1，再用 20ms 进
  Q2，此时较早在 Q2 等待的 B 可先运行。这保留了已经消耗多少服务的信息，不能等同于始终按 prompt 长度排序。
- A 的 session 已消费 100ms，tool wait 20min 后，新 round prompt=5；MLFQ 重新从
  Q0 开始。PLAS 保留 100ms 历史，处于 [70,150) 对应的 Q3；新 session B 从 Q0 开始。
- S=100s 的重 session 仅等待 60s，旧固定阈值 PLAS 会被提到最高级；新 W/S=0.6，
  不满足 beta=10。等待更久可能提升，但不会删除真实 S。

离散队列有时间片和服务分类语义。以更低排序成本解释全部设计是不充分的；本项目仍会
每步 sort ready requests，未对连续 LAS 与离散 PLAS 的排序成本做专门性能对照。

### 6.4 抢占和恢复保护

高优先级 waiting request 需要 slot/token budget 时，调用 vLLM 原生抢占。目标 batch
全部能容纳时保留 resident calls，避免只为同 batch 内顺序而换出。策略受害者延到下一
调度步恢复，避免 native offload 把同一步新发起的 LOAD 误作待 flush 的 STORE。
恢复调用必须先越过旧逻辑 frontier 才能再次被策略抢占，防止重复重算形成活锁；原生
显存压力抢占仍由 vLLM 处理。

如果 running 为空、上一轮没有模型工作/新传输，而完成 CPU load 的请求被 priority
队首阻挡，则先 drain 持有 KV 的 skipped queue。不是跳过 connector 的传输安全检查。
pending work 连续无模型执行 5 秒后记录 idle 快照，180 秒后失败；没有 pending request
的真实 tool wait 不触发该条件。

## 7. KV 缓存与 offload：需要准确区分的行为

### 7.1 原完整对照采用 prompt-only

本机 native offload 默认 `offload_prompt_only=True`，原五策略没有覆盖该默认。
prompt chunks 随 prefill 进展异步进入 DRAM，decode 后新增 KV 不在该轮 eligible 范围。
下一轮中这些旧输出成为 prompt，届时才按 prompt 规则处理。FCFS 同样开启 GPU prefix
cache 和 64 GiB DRAM cache，并非“只有 PLAS 会缓存”。

这里的 offload 是建立 DRAM 副本，**不是写完立即从 GPU 删除 KV**。GPU 空间何时回收
由请求生命周期与缓存分配决定；打开 decode offload 不自动增大 GPU 可用容量。
full offload 改变的是可保存、可恢复的块范围，也会改变后续访问与驱逐轨迹。

原生抢占释放请求的 GPU block ownership，并把 computed count 清零，但保留输出 IDs；
free 并不立即抹掉 block 数据/hash。恢复时组合使用：GPU prefix hit → DRAM 可用连续前缀
的异步回载 → 对剩余已知 token IDs 重计算 KV → 继续生成。
**没有对整条请求进行“重算还是回载”的二选一成本比较**；当前决定来自缓存可用性和
前缀命中，不是比较估计的 T_load 与 T_recompute。

例如 prompt=60K、已生成 4K，GPU KV 后来被覆盖：prompt-only 下可能加载 60K，再重建
4K 历史输出的 KV；full offload 若有相应完整块且未逐出，可加载更多历史。
重建旧输出 KV 不重新采样旧 token。最后未完整的 block、未完成异步 store 及被 LRU 驱逐
的 blocks 仍可能要重算；设置 false 不等于每个历史 token 一定能恢复。

### 7.2 LRU 与容量指标

CPU 存储不足会驱逐 idle、可驱逐且未被本次 store 保护的 blocks；in-flight blocks 被 pin。
原日志的 `cpu_cache_usage_perc` 主要计入 pinned/read-write 占用，排除了 idle evictable
数据，**0% 不表示 DRAM cache 为空或从未满**。原对照未持久化全部 CPU eviction/residency
事件，因此不能从旧日志恢复精确的容量驱逐数或把每次 miss 都归因于容量。

## 8. 实验清单、状态和数据血缘

| 实验 | 设置/目的 | 状态及解释 |
| --- | --- | --- |
| 早期 exporter/Rust dry-run | 全公开 CSV、32K/64K/128K 检查，不运行模型 | 结构校验；不是性能测量 |
| 最小真实 session | s00006，prompt=11,857，output=2，完整单轮 | 成功验证 server、IDs、usage、TTFT 等 |
| 隔离 profile | 32/659，逐 session 串行，省略 arrival/tool wait | 完整成功，6857.93s；原始 run07 后被独立复制复用 |
| 原始并发 FCFS | 主 workload，wait scale=1 | run07 完整成功，后续保留复用 |
| MLFQ 阻塞定位 | 实际 scheduler CPU 回归、GPU mixed-context 变体 | 发现异步 KV holder 被队首阻塞；已修复 |
| MLFQ aging 对照 | 32 sessions 首两轮共58，output≤64、arrival间隔20ms、wait250ms | 1s aging 部分运行；55.3s aging 完整运行；见第10节 |
| 原固定阈值 PLAS | 完整 workload 尝试，run08 | 3h 超时，350/659，不作完整耗时比较 |
| PLAS 修正前后小验证 | 同一个32/58变体，fresh server | 两者均完成，未测出短变体加速 |
| 最终 prompt-only 五策略 | 32/659；run09 汇总 | 全部完整成功；复用 profile/FCFS/MLFQ，仅新跑 PLAS 和两种 SRPT |
| prompt+decode 验证01 | 8/16，GPU0.375GiB、CPU0.25GiB、maxctx2048、maxseq2、batch512、chunk256 | 请求全部完成，但 PLAS load=0 未覆盖路径，gate 阻止完整实验 |
| prompt+decode 验证02 | 8/16，GPU0.5GiB、CPU1.5GiB、maxctx4096，其余同上；首轮1024+256，次轮prefix1280+input512+output32，wait1s | 两策略均覆盖抢占、load/store、驱逐，通过 |
| prompt+decode 完整运行 | 主 workload，48/64GiB，FCFS→MLFQ→PLAS | 三组均完成32/659；2026-11-29 06:49 UTC+8结束 |
| DRAM capacity pilot | 10/119，GPU48GiB，DRAM8/32/128GiB × 三策略 | 九组均完成；2026-11-29 12:38 UTC+8结束 |

关键原路径：

- `results/overnight-gpu0-20261126-07`：原始完整 profile/FCFS 和后来被停止的 MLFQ。
- `results/overnight-gpu0-20261126-08`：复用 profile/FCFS，完成 MLFQ，旧 PLAS 超时。
- `results/overnight-gpu0-20261127-09`：五策略完整汇总，含各阶段原配置、resume/hash 血缘。
- `results/overnight-mlfq-diagnosis-20261126`、`overnight-plas-diagnosis-20261127`：修复证据。
- `results/offload-all-gpu0-20261129-02`：完整 prompt+decode 及通过的验证。
- `results/dram-sweep-gpu0-10s-20261129-01`：完整九组容量实验。

早期 startup、Unicode/SSE、validation 中断/失败 run 也归档保留。主实验历史中存在用户
明确要求先启动而记录的 `validation-override.json`；不能把它写成全部早期通用 validation
gate 均通过。后来真实完成的全量对照及针对性修复验证分别报告。

## 9. 完整 prompt-only 结果

### 9.1 Latency、throughput、公平性

各策略均 32 sessions / 659 rounds，逻辑 prompt=32,159,066，output=347,717。
wall 是实际重放时长，不含 server 启动；JCT 单位分钟，TTFT 单位秒，TPOT 单位毫秒。

| policy | wall min | mean JCT | median JCT | P95 JCT | median TTFT s | median TPOT ms | output tok/s | Jain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 74.01 | 26.56 | 27.50 | 67.81 | 31.457 | 33.14 | 78.30 | 0.5484 |
| MLFQ | 97.50 | 33.19 | 17.70 | 87.22 | 1.168 | 38.07 | 59.44 | 0.4805 |
| PLAS | 81.05 | 29.64 | 21.03 | 73.35 | 2.461 | 30.47 | 71.51 | 0.5959 |
| Request SRPT | 93.78 | 26.14 | 13.56 | 74.88 | 0.799 | 44.41 | 61.80 | 0.5829 |
| Session SRPT | 74.92 | 15.67 | 5.66 | 60.76 | 0.629 | 35.91 | 77.35 | 0.7879 |

PLAS 相对 FCFS：wall **+9.51%**，mean JCT **+11.59%**，median **−23.54%**，P95
**+8.17%**，median TTFT **−92.18%**。MLFQ wall **+31.73%**，median JCT **−35.65%**。
逐 session 配对，与 FCFS 相比更快/更慢：MLFQ 14/18、PLAS 14/18、Request SRPT 19/13、
Session SRPT 28/4。“更快”必须说明是首 token、多数 session、平均 session 还是最终 drain。

Jain 使用 inverse normalized slowdown，不是输出 token 数公平性。分母为实际隔离 session
运行时长加该 session trace tool wait，保留了外部等待的口径。公平性更高也不代表总耗时更短。

### 9.2 执行、重算和抢占

| policy | 策略抢占 | 总请求抢占 | 实际 prompt 计算 tokens | 重复 prompt tokens | 平均非空 batch calls | 整 batch 无逻辑进度窗口 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 0 | 0 | 7,518,938 | 0 | 3.273 | 0 |
| MLFQ | 1,327 | 1,337 | 9,449,471 | 5,377,717 | 2.487 | 142.744 |
| PLAS | 462 | 464 | 5,261,352 | 1,196,926 | 2.367 | 6.868 |
| Request SRPT | 529 | 529 | 4,136,128 | 125,510 | 3.011 | 0.258 |
| Session SRPT | 448 | 448 | 3,606,476 | 20,306 | 2.915 | 0 |

旧 events 的 prompt 区间被截断在原 prompt 长度，因此“重复 prompt”**没有覆盖已经生成
的输出历史重建**。它不是完整重计算量；新模式才增加该维度。整 batch 无逻辑进度表示
未超过各 call 旧 frontier，不是 GPU 什么也没做；混合 batch 中一部分重算、另一部分推进
不会全部被计入这个量。多个 call 的无进度时间相加会重叠，也不能解释为独占 wall penalty。

FCFS 与 PLAS 逻辑 prompt 总量相同。API cached prompt tokens 分别 24,640,128 与
28,094,640；物理 prompt 计算少了 2,257,586，并不意味着少服务了请求。
调度改变了前缀局部性/实际命中和重复工作。该计数不能单独证明是 DRAM 命中提升：
API cached 统计和执行区间的口径在抢占恢复场景下也不完全相同。

### 9.3 DRAM 传输

原数据取自 native 周期日志，每条是该 interval 的统计，按 interval 求和。

| policy | load jobs | store jobs | load GiB | store GiB | 累计 load s | 累计 store s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 243 | 4,048 | 712.67 | 923.95 | 30.68 | 50.56 |
| MLFQ | 841 | 2,522 | 3,971.86 | 552.09 | 172.03 | 31.36 |
| PLAS | 367 | 2,459 | 1,399.20 | 547.05 | 60.99 | 30.98 |
| Request SRPT | 38 | 2,360 | 122.08 | 511.34 | 5.44 | 27.48 |
| Session SRPT | 4 | 2,149 | 20.61 | 441.40 | 0.95 | 23.68 |

load job 覆盖 100%；FCFS/MLFQ 的 store 周期日志分别覆盖约 99.51%/99.21%，其尾部未
完整 flush，因此字节/时间是已记录部分。其余三策略覆盖 100%。操作耗时会与模型执行
及其他操作重叠，不能把传输累计秒数、重算窗口、host gap 直接相加成总耗时原因。

### 9.4 host 间隙的证据边界

测量执行窗口之外的时间：FCFS 145.0s、MLFQ 363.2s、PLAS 377.5s、Request SRPT
1708.6s、Session SRPT 598.3s。它混合了 CPU 排序、profile 查询、日志、前后端调度和
session/tool 空闲，不能全归因于算法排序。Request SRPT 逐次扫描 profile segments 的
实现可能带来较大 CPU 开销，但未做 profiler/干预对照，仍是待验证推断。

## 10. 修复与小规模实验能支持什么

### 10.1 MLFQ：阻塞与时间尺度

最初全量 MLFQ 停在少量 rounds，原因包括 priority 队首与持有已加载 KV 的 skipped
requests 形成进展阻塞，以及恢复中再次抢占的活锁风险。修复保持 native KV 安全约束，
增加受害者隔步恢复、恢复进度保护和必要的 KV drain；CPU 实际 scheduler 回归复现旧问题。

同一 32-session / 58-round、保留混合长上下文的短变体：

- 1s aging 的部分运行只完成 18 条，记录 1,480 次策略抢占、28 次 KV drain；手动停止。
- 55.312s aging 完整完成 58 条、0 失败，184.626s，111 次策略抢占、29 load jobs。

两者 scheduler/replayer 和 workload hash 一致，但前者未完成，不能计算完整运行加速比。
它支持“固定短 aging 会造成严重 churn”的诊断。最长单轮 prefill 约 27.7s，1s aging
会在大 prefill 完成前反复提升，应与实际执行窗口、prefill 时间和恢复成本匹配。

### 10.2 PLAS：防饥饿机制与信息保留

旧固定阈值 PLAS 在 3h 后仅 350/659，策略抢占 3,739，至少 962 次推断 level 重置；
物理 prompt 59.42M，其中重复 prompt 56.27M。它是部分失败运行，不与 FCFS 的完整
74.01min 作倍数比较。固定提升会不断把重 session 推回最高级，削弱 attained-service 排序。

修正 W/S 规则后，全量完成 659，462 次策略抢占、15 次显式 boost。与此同时，短变体
修复前/后均 58 条成功、194 次抢占，耗时 182.596/182.595s，**没有测到加速**。
CPU 验证的是旧规则的错误提升被纠正；短 GPU 验证的是完成性。全量改善仍包含运行差异，
不能从这些证据推出每一毫秒收益的因果来源。

### 10.3 值得在课程报告讨论的结论

以下前三项的数值例子限定于 **prompt-only**；prompt+decode 的胜负变化见第 11 节。

- **更好的优先级不保证更好的实际性能。** PLAS median/TTFT 改善，但总耗时与 mean/P95
  更差，且 batch 较小；说明资源利用与服务顺序要一起看。
- **防饥饿可能削弱算法想保留的信息。** 频繁把重 session 提回最高级会冲淡历史服务
  分类。W/S 提升是较合适的改法，但阈值与缓存恢复成本仍有交互。
- **“更快”有多个含义。** 相同输出总量下 FCFS drain 更快，Session SRPT 的平均 session
  完成更快，PLAS 首 token 更快；公平性和 tail 也可能走向不同方向。
- **参数必须匹配时间尺度。** q 来自约 16.8ms 隔离 decode，而高负载 batch 的 decode
  median 接近 28–40ms，长 prefill 达数十秒；用固定毫秒阈值跨场景套用并不可靠。
- **缓存命中减少的计算不是免费吞吐。** 额外传输、恢复历史、较小 batch 和 host 间隙
  可能抵消减少的 prefill；第 11、12 节的对照进一步显示缓存配置与恢复路径的关联。

## 11. prompt+decode 实验与低干扰统计

### 11.1 完整实验设置

FCFS、MLFQ、PLAS 三策略；同一 32/659 trace、模型、48/64GiB KV、4 slots、4096/2048
batch/chunk、eager；显式 `offload_prompt_only=false`。在线参数从 run09 固定复制，
不重新校准，不重用旧模式 profile 作为 oracle 或 normalized slowdown 分母。
FCFS 也重跑，避免把修改缓存模式后的 PLAS 直接对比旧 FCFS 而归因于策略。

新 `engine_signature` 和 server command 记录 offload mode。开关由已有 native connector
支持，新增计数和 launcher 支持均在本项目中实现，不修改本机 vLLM checkout。

### 11.2 指标定义

| 新增指标 | 采集方式与限制 |
| --- | --- |
| prompt/history 重计算 | 抢占前记录有效 KV frontier；恢复实际执行区间与旧 frontier 求交，在原 prompt 边界分割；重复恢复重复计数 |
| history 含义 | 本次 call 已生成的输出；上一轮输出进入下一轮后属于下一轮 prompt |
| GPU/DRAM hit tokens | 仅成功分配/接纳的请求计数，区分 initial admission 和 post-preemption resume，避免失败/延迟 lookup 重复统计 |
| DRAM hits | 计划的回载 token 数，不等同于最终成功使用；完成传输字节数单独报告 |
| DRAM eviction | 直接累计 manager 成功 prepare_store 返回的 evicted keys 数量；chunk_bytes 可换算字节 |
| DRAM occupancy | resident 包含 idle evictable；每5s/完成时采样，peak 是采样下界 |
| load/store 字节与时间 | 累计 native worker completion stats，不依赖周期日志；不新增 CUDA 同步 |
| actual batch | 本步真正 scheduled requests 数的分布，以及按执行时间加权的大小 |
| no logical progress | computed-position high-water mark 和 output count 均未增加；整 batch 窗口只计一次，per-call 窗口可能重叠 |
| transfer tail | scheduled 与 completed jobs 差值；停止 server 前留短 drain，报告未收齐尾部 |

hot path 仅作每个 scheduled call 的常数次整数/浮点更新，不扫 token 列表或 KV 内容。
每 5s 写累计汇总，每个完成请求写一次成本记录；替代旧版每步 JSON。不开 CUPTI、
Nsight、逐 token 事件、tensor copy 或额外 GPU 同步。

CPU 四请求微基准每步约 30.5μs，约 30ms 窗口的 0.10%。实际 GPU 压力验证：

| case | 完成 round | 策略/总抢占计数口径 | DRAM evicted chunks | load bytes | resume DRAM history hit tokens | 采集CPU/执行窗口 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 最小 session | 1 | 无抢占 | 0 | 0 | 0 | 0.034% |
| MLFQ 压力02 | 16 | 37 total preemptions | 144 | 7,044,333,568 | 3,008 | 0.113% |
| PLAS 压力02 | 16 | 55 total preemptions | 148 | 8,231,321,600 | 3,088 | 0.114% |

两种压力验证的未收齐 transfer tail 均为 0；prompt/history 重计算和 GPU hits 也已覆盖。
计数器耗时不是严格吞吐 A/B：它未覆盖所有 dispatch/timer 成本。验证 gate 使用 2%
上限防止显著干扰，不能把 gate 当作完整实验时刻均低于 2% 的证明。

与旧 prompt-only 比较还存在**日志模式改变**，因此小幅性能差异不能全部归因于 offload。
full offload 可能减少恢复计算，也可能增加 D2H、DRAM 占用与 LRU 逐出；没有预设它必然更快。

### 11.3 三策略完整结果

三组均成功完成 32 sessions / 659 calls / 347,717 新输出 tokens；失败列表为空，
最终 active requests=0，load/store pending jobs=0。监督器完成时间为
2026-11-28 22:49:05 UTC（11 月 29 日 06:49:05 UTC+8）。

| policy | wall min | mean JCT min | median JCT min | P95 JCT min | median TTFT s | median TPOT ms | output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 78.44 | 28.98 | 31.54 | 72.20 | 29.688 | 32.79 | 73.88 |
| MLFQ | 109.13 | 38.20 | 29.58 | 96.25 | 1.252 | 45.46 | 53.10 |
| PLAS | 70.87 | 22.61 | 18.45 | 61.59 | 1.634 | 31.52 | 81.78 |

PLAS 相对同模式 FCFS：mean JCT **−21.99%**，wall **−9.66%**。
三种在线策略中，mean JCT/wall 的最佳者从 prompt-only 的 FCFS 变为 PLAS。
**TTFT、TPOT 并没有发生相同的名次翻转**：prompt-only 时 PLAS 的这两项 median
已经优于 FCFS，而 MLFQ 在两种模式下 median TTFT 都最低。不能说所有指标规律相同。

独立子图便于课堂逐步揭示，横纵轴一致；图中只比较三种在线策略，不包含两个 oracle：

![Prompt-only mean JCT](presentation/figures/finding1_prompt_only_mean_jct.png)

![Prompt+decode mean JCT](presentation/figures/finding1_prompt_and_decode_mean_jct.png)

### 11.4 抢占、恢复与 batching

| 指标 | FCFS | MLFQ | PLAS |
| --- | ---: | ---: | ---: |
| 总请求抢占 | 0 | 1,761 | 422 |
| 策略触发抢占 | 0 | 1,741 | 419 |
| 重算 prompt tokens | 0 | 12,031,674 | 1,180,414 |
| 重算本轮生成历史 tokens | 0 | 331,548 | 54,755 |
| DRAM load GiB | 524.805 | 3,900.621 | 558.264 |
| DRAM store GiB | 1,177.350 | 728.139 | 584.908 |
| load jobs | 181 | 808 | 177 |
| 累计 load-operation 秒 | 22.623 | 168.523 | 24.311 |
| 累计 store-operation 秒 | 64.866 | 40.955 | 32.648 |
| DRAM 累计驱逐 chunks | 570,035 | 340,039 | 266,705 |
| 平均非空 batch calls（按 step） | 3.278 | 2.712 | 3.045 |
| 平均非空 batch calls（按执行时间） | 3.550 | 3.016 | 3.266 |
| 整 batch 无逻辑进度执行秒 | 0 | 430.282 | 15.076 |
| 采集CPU耗时 / 执行窗口 | 0.0652% | 0.0518% | 0.0737% |

总抢占来自 native request/aggregate counters，策略抢占来自本项目 `preempt` events。
前者还包括未由策略日志记录的原生内存压力抢占；两种口径不能交叉比较。
FCFS 没有主动优先级抢占，在这些实验中 native 总抢占也确实为零；一般而言原生
FCFS 在显存不足时仍可触发内存抢占，不能将“任何 FCFS 运行总是零”当作引擎保证。

下表仅统计 **post-preemption resume** 时的累计命中量，与 initial admission 分开：

| 恢复时命中 tokens | FCFS | MLFQ | PLAS |
| --- | ---: | ---: | ---: |
| GPU prompt | 0 | 35,900,365 | 10,286,087 |
| GPU 本轮生成历史 | 0 | 595,059 | 148,233 |
| DRAM prompt | 0 | 25,152,862 | 1,180,892 |
| DRAM 本轮生成历史 | 0 | 809,650 | 16,068 |

相同位置可在多次恢复中重复计入，DRAM hit 是成功接纳后的计划加载量，不等于唯一
resident tokens。FCFS 无 resume hits，但有 initial admission 和跨轮普通 prefix 复用。
其累计 DRAM 驱逐 chunks 甚至比两种抢占策略多，因此驱逐量也不是抢占次数的替代指标。

这些数据支持“MLFQ 的重复工作与恢复流量明显更多”；**不能把全部 DRAM read 当作
抢占损失，也不能把全部 JCT 差额换算为抢占耗时**。传输可能与计算重叠，batch 内也
可能同时存在恢复与有效推进。本项目未测得各因素对端到端差额的独立贡献。

### 11.5 两种 offload coverage 的 PLAS 对照

| 指标 | prompt-only | prompt+decode |
| --- | ---: | ---: |
| mean JCT min | 29.637 | 22.611 |
| 策略 / 总抢占 | 462 / 464 | 419 / 422 |
| 重算 prompt tokens | 1,196,926 | 1,180,414 |
| 重算本轮生成历史 tokens | 未采集 | 54,755 |
| DRAM load GiB | 1,399.197 | 558.264 |
| 平均非空 batch calls | 2.367 | 3.045 |
| 整 batch 无逻辑进度执行秒 | 6.868 | 15.076 |

load 下降 **60.10%**、平均 batch 增加 **28.64%**，而重算 prompt 仅下降 **1.38%**；
无进度执行窗口反而增加。不能写成“打开 decode offload 消除了重算”或“所有成本都下降”。
旧模式没有生成历史重算计数，因此也不能量化其跨模式下降幅度。

更保守的结论是：**KV offload coverage 改变了观测到的恢复行为、batching 与策略胜负。**
单次实验与日志模式差异限制了因果解释；需要重复运行和分项消融才能确认各机制贡献。
原始 telemetry、call-costs 和 session/request 表已展开到
[prompt-and-decode](artifacts/readable/prompt-and-decode/)，六组可比指标及源文件哈希见
[presentation evidence](presentation/data/evidence.json)。

## 12. 已完成的 DRAM 容量实验

### 12.1 小 workload

从当前 32 个中选择 depth≤32 的候选，seed=0，provider 等额、context-bin round-robin。
5 Claude + 5 Codex，保留完整 119 rounds（短/中/长=3/4/3，context 四档=2/3/2/3），
目标输出 44,678 tokens，最大 prompt+output 121,104。没有截断输出或 tool wait。
Poisson λ=0.5/s、seed=1 重新生成一次到达，最后在 14.724s；九组共用这份 CSV。
工具等待合计 50.575s，单次最大 10.056s。限制 depth 是缩短 pilot 的选择偏差，应明确报告。

### 12.2 九组 factorial 对照

| 改变项 | 值 |
| --- | --- |
| DRAM KV | 8、32、128 GiB |
| scheduler | FCFS、MLFQ、PLAS |
| 固定项 | GPU0、GPU KV48GiB、相同模型与128K配置、prompt+decode、相同在线参数和低开销统计 |
| 执行顺序 | seed=0 固定打乱九个 cells；每组 fresh server/cache |
| 超时 | 每 cell replay 1800s，startup另计1200s；可用 --policy-timeout 修改 |

8/32/128GiB 分别约容纳 65,536/262,144/1,048,576 tokens。最小档无法保住单条最长
prompt 的全部 KV；求各 session 最大可见上下文之和约 81.54GiB，可见新引入 token
位置总量上界估算 111.03GiB。因此最大档用于观察容量足够大后是否趋于饱和。
这些不是实际同时占用峰值，最终仍要依赖 eviction/occupancy 计数确认。

`configs/dram_sweep_10s.json` 固定计划、哈希、参数和九组顺序。启动器默认只 preview；
显式 --run 才启动，要求当前完整三策略 run 成功完成、代码和参数与验证版本匹配，并
获取相同 nonblocking GPU0 lock。不会在当前实验完成后自动排队启动。

每组输出 metrics、sessions/requests CSV、telemetry-summary、call-costs；总表为
`sweep-comparison.csv/json`。每个容量用**同容量的 10-session FCFS**作为 baseline，
不复用 32-session FCFS。timeout 保留部分日志并继续下一组；引擎/计量错误停止诊断。
九组全部完成且无失败，每组均119 calls / 44,678输出 tokens；最终 transfer tail 为零。
监督器在 2026-11-29 04:38:17 UTC（12:38:17 UTC+8）结束。

### 12.3 九组完整性能与成本

wall/JCT 单位为秒，TTFT 单位为秒；抢占列采用总请求抢占。

| DRAM GiB | policy | wall s | mean JCT s | median JCT s | median TTFT s | 总抢占 | 重算 prompt | 重算生成历史 | load GiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | FCFS | 550.19 | 313.08 | 398.28 | 8.760 | 0 | 0 | 0 | 0 |
| 8 | MLFQ | 561.29 | 309.73 | 286.10 | 0.571 | 124 | 124,165 | 2,654 | 0 |
| 8 | PLAS | 548.55 | 290.92 | 351.02 | 4.562 | 81 | 99 | 345 | 0 |
| 32 | FCFS | 547.77 | 314.59 | 398.20 | 8.192 | 0 | 0 | 0 | 0 |
| 32 | MLFQ | 551.76 | 308.20 | 288.85 | 0.672 | 137 | 97,662 | 2,924 | 0 |
| 32 | PLAS | 536.69 | 285.63 | 340.98 | 4.150 | 80 | 76 | 372 | 0 |
| 128 | FCFS | 546.74 | 312.01 | 393.40 | 8.244 | 0 | 0 | 0 | 0 |
| 128 | MLFQ | 532.24 | 292.40 | 279.76 | 0.568 | 120 | 11 | 686 | 31.734 |
| 128 | PLAS | 542.88 | 288.96 | 345.89 | 4.459 | 79 | 87 | 346 | 0 |

PLAS 的 mean JCT 在三个容量中均低于同容量 FCFS，但最短 wall 不始终属于 PLAS。
这些是单次 pilot，几秒级 wall 差异不能作为稳定提升；32-session 的巨大差异也不能直接
套用到这个较浅、总等待较少的子集。全部精确指标见
[sweep-comparison.csv](artifacts/readable/dram-sweep/sweep-comparison.csv)。

### 12.4 为什么只有 128 GiB MLFQ 回载

| MLFQ 的 DRAM GiB | 总抢占 | 累计驱逐 GiB | 恢复GPU prompt hits | 恢复DRAM prompt hits | 恢复DRAM history hits | load jobs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 124 | 212.521 | 5,005,518 | 0 | 0 | 0 |
| 32 | 137 | 108.188 | 5,085,311 | 0 | 0 | 0 |
| 128 | 120 | 0 | 4,113,928 | 255,928 | 4,040 | 10 |

128 GiB 下的十次 load 都是抢占后恢复，initial-admission DRAM loads 为零。
其抢占反而略少，**不是因为抢占更多才有回载**；数据与“大容量留住了可回载副本”一致。
8/32 GiB 下有较多驱逐，恢复可能 GPU 命中或对 DRAM 缺失部分重算。

PLAS 各档恢复 GPU prompt hits 约 1.69–1.85M，重算 prompt 仅 76–99；零 load 可以与
很好的 GPU 复用共存，不能据此认定 connector 没工作。128 GiB 三策略均无 DRAM 驱逐。
九组无进度整 batch 执行窗口均为零，计数采集耗时约执行窗口的 0.069–0.075%。
当前记录不能逐块证明每次 miss 的成因；“不抢占会更快”仍需替代策略实测。

## 13. 指标口径与解释限制

- JCT：从合成 planned release 到最后一轮完成，含排队、执行、导出的 tool wait，
  不含未重放的原始 human think gaps，不能解释为原始用户 session 的真实墙钟时长。
  run origin 在分析器中由首轮 submit−arrival 推定，不把 server startup 算入重放 wall。
- TTFT：客户端发出 HTTP 到首 token 的时间，包含排队，不是纯 prefill kernel 时间。
- TPOT：`(complete−post−TTFT)/(actual_output−1)`；单 token 输出为 undefined，不填 0。
- Throughput：实际成功输出 token 总数 / 重放 wall。
- normalized slowdown：并发 JCT /（实测无等待隔离 session duration + trace tool wait）。
  Jain 对 inverse slowdown 计算；full-offload 未生成匹配隔离参考时不报告该公平性数值。
- “mean JCT / output tokens”的逐 session 归一化与 raw mean JCT 不同。离线近似统计见
  `program-token-latency.json`；长 prompt、仅1输出 token 的 session 会支配均值。
  换指标也不能自动解释 PLAS 差异或等同论文完整定义。
- 主对照每策略只有一次完整运行，无多 seed/置信区间。旧阶段复用、缓存状态、实际
  输出差异和单机系统噪声都应在报告结论中保留。
- 本项目没有对 cache policy、queue bins、anti-starvation beta、batch size 等逐一做独立
  ablation；相关计数支持机制线索，不能把全部总耗时差异归因给某一个因素。

## 14. 运行、检查和后续命令

### 14.1 在任意机器离线看结果

直接查看 `artifacts/readable/` 的 CSV/JSON/PNG/PDF，不需要 GPU、vLLM 或模型。
需要原始日志时，先按下一节 restore。只跑数据/脚本检查：

```bash
python3 scripts/archive_results.py verify
python3 scripts/validate_replay_workload.py \
  --trace workloads/tracelab_128k_32s_seed0.csv \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json --max-model-len 131072
python3 -m unittest discover -s tests -p test_dram_sweep.py -v
```

含真实 vLLM scheduler 的 CPU 测试使用本机现有环境：

```bash
UV_CACHE_DIR=/tmp/agentic-uv-cache VLLM_CACHE_ROOT=/tmp/agentic-vllm-cache \
VLLM_TARGET_DEVICE=cpu /snap/astral-uv/current/bin/uv run --no-project -- \
  /mnt/data2/rssun/work/kvsim_env/bin/python -m unittest discover -s tests -v
```

已有验证记录：PLAS 修复阶段58项、aggregate telemetry阶段64项完整CPU测试；DRAM准备
新增6项和16项 supervisor 回归通过。CPU scheduler tests 使用合成 runner outputs，
不能替代真实 GPU 执行；具体历史日志已归档。

### 14.2 容量 sweep 的历史启动方法（当前实验已完成）

预览不访问 GPU、不起 daemon：`python3 scripts/launch_dram_sweep.py`。
只有需要重新实验时，才在服务器显式运行：

```bash
UV_CACHE_DIR=/mnt/data2/rssun/CSCI5540-Agentic-Serving/results/uv-cache \
/snap/astral-uv/current/bin/uv run --no-project -- \
/mnt/data2/rssun/work/kvsim_env/bin/python scripts/launch_dram_sweep.py \
  --run --output results/dram-sweep-gpu0-10s-01
```

监督器 detached，stdin关闭、输出写文件、忽略SIGHUP，模型离线读取。状态在各 run 的
`status.json` / `supervisor.log`。如用户需要停止，在目标 run 目录创建 STOP；脚本仅清理
自己启动的 server/client 和从自身日志识别出的 mmap，不清理其他任务。
旧完整 run 默认 startup20min、profile6h、policy3h；新 sweep 每 cell replay30min。

模型位置和 Python 环境路径是服务器本地路径，在其他机器需要重新配置。恢复 vLLM 时
先 checkout 保存的 revision，再 review/apply `reproducibility/vllm-local.patch` 并放回
untracked source；Torch/CUDA 扩展和模型权重仍需单独安装/下载。freeze 清单不是一键
跨机器可安装的 lockfile，不包含本地构建产物。

## 15. GitHub 数据快照、恢复与清理

### 15.1 上传内容与体积

本次 `artifacts/latest.json` 指向 `snapshots/20261130T051615Z/index.json`；
旧的 `20261128T184629Z` 快照保留，可追踪当时的部分进展。

| 项目 | 数值 |
| --- | ---: |
| 原始归档路径数 | 1,380 |
| 去重后内容对象 | 712 |
| 含重复副本的原始字节 | 3,498,194,141（约3.26 GiB） |
| 去重未压缩字节 | 1,066,420,892 |
| 本快照引用的 gzip objects 总字节 | 103,878,056（约99.07 MiB） |
| 最大单个 gzip | 13,458,038 bytes（约12.83 MiB） |

另有少量便于浏览的展开 summary/CSV/plots。所有压缩对象逐一解压并核对 SHA-256。
相同 profile/FCFS 副本只存一份对象，但 index 保留其所有原路径、大小和时间信息。
包含已完成/失败/中断结果、旧诊断、冻结代码、原始 events/replay、profile、参数与命令；
不只是结果截图。历史中断日志可能只含完整行前缀；各文件采集时刻不同，不是协调一致
的引擎 checkpoint。最新快照的两组后续正式实验已经完成，旧快照保留原状态。

不上传 runtime/JIT caches、uv cache、GPU lock、Python 环境二进制、模型权重和上游
DuckDB。选中 32/10-session trace 已直接提交，上游公开数据可按固定 revision/release
重新下载。GitHub 普通仓库限制单文件100MiB；本快照最大对象远低于此限制，当前无需
Git LFS。参见 [GitHub 官方文件大小说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。

### 15.2 校验和恢复

```bash
# 只校验压缩对象，无需模型/vLLM/GPU
python3 scripts/archive_results.py verify

# 完整恢复到一个新目录，避免覆盖现有数据（约数GiB展开空间）
python3 scripts/archive_results.py restore --destination restored

# 或仅恢复完整五策略汇总的原始目录
python3 scripts/archive_results.py restore --destination restored-five \
  --prefix results/overnight-gpu0-20261127-09/
```

恢复会逐文件校验 SHA-256，拒绝覆盖已存在文件及逃逸 destination 的路径。
例如恢复后可运行 `python3 restored/results/scheduler-analysis-20261129/analyze.py`，
从恢复的原始 events/profile 重算证据；绘图另需 matplotlib，现成图已经提交。

本次快照后的新数据不会自动上传。仍可访问服务器时可以刷新：

```bash
python3 scripts/archive_results.py export
python3 scripts/archive_results.py verify
```

新 snapshot 复用已有 objects，保留旧 snapshot，不重写原实验；之后需更新本文的日期、
状态与表格，再 commit/push。**仅 commit 未 push 不能保证从 GitHub 获取。**
本次整理未自动执行 add/commit/push。

### 15.3 文档合并与保留范围

以下中间说明已合并后从工作区删除：`fcfs_replay_dry_run.md`、
`tracelab_workload_analysis.md`、`scheduling_implementation.md`、`offload_experiments.md`、
`dram_capacity_experiments.md`。原文同时保存在本次归档，可按文件名前缀恢复。
保留 `README.md` 作为入口、本总报告、proposal 源码/PDF、文献、所有实验代码和测试。
新增 [DISCUSSION.md](DISCUSSION.md) 保存机制讨论、参数与答辩边界；
[RELATED_WORK.md](RELATED_WORK.md) 保存相关工作；[presentation/](presentation/README.md)
保存独立子图、精确数据与讲解建议。上述文档均纳入本次建议提交。
服务器 `results/` 原始目录不删除。后续论文报告应优先引用完整对照与明确的设置，不把
早期失败、短变体、运行中数据或计划混成同一张性能表。
