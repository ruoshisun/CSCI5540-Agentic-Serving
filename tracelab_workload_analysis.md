# TraceLab 工作负载分析：与 Session-Aware Scheduling 的关系

## 一、项目背景与分析目的

Coding agent 的一个用户任务通常会触发多轮相互依赖的 LLM 调用，并在调用之间执行搜索、
读写文件、运行程序或等待用户输入等工具操作。后续 round 只有在前一轮模型输出和工具
调用完成后才能释放，因此一个 session 的端到端完成时间是整条依赖链上所有模型服务、
排队和工具等待的累积结果。

现有 LLM engine 通常以单个 ready request 为调度单位。Request FCFS 按当前请求到达时间
排序，但一个 session 在完成工具等待、提交下一轮时会被视为新的 request；调度器不会
保留它此前已经获得的 GPU 服务。Session-aware PLAS 则为每个 session 保存累计 attained
service，并优先调度累计服务较少的 ready session。

我们的最终目标是在同一个 vLLM engine、同一模型和同一 workload 下，对比 request-local
FCFS/MLFQ 与 session-aware PLAS，测量 session completion time、TTFT、TPOT、throughput、
normalized slowdown 和 fairness。

在实现调度策略前，需要先确认真实 coding-agent workload 是否具备让 session awareness
产生影响的条件。本分析集中回答三个前置问题：

1. 不同 session 的长度和累计工作量是否差异显著？
2. 同一 session 中的 context/prefix 是否会增长，从而改变每轮实际模型服务量？
3. Tool delay 是否会让 session 反复离开并重新进入 ready set？

如果 session 都很短、每轮服务量接近、也没有明显工具等待，那么 PLAS 很可能没有必要；
反之，长尾 session、增长上下文和高度变化的 tool wait 会共同构成研究 session-aware
scheduling 的合理动机。

需要强调：TraceLab workload analysis 只能验证这些前提是否存在，不能直接证明 PLAS 比
FCFS 更快。调度性能结论必须来自后续在相同 workload 下完成的对照 replay 实验。

## 二、复现状态

- 官方仓库：`https://github.com/uw-syfi/TraceLab.git`
- 当前 commit：`5c6550b0d08beff983e9159fe2575e7a2334c8c1`
- 本地目录：`external/TraceLab`
- 公开数据集版本：TraceLab release `v0.0.1`
- DuckDB 路径：`external/TraceLab/trace/syfi_coding_trace.duckdb`
- DuckDB 大小：95 MB
- SHA-256 校验值：`97715265367cc72376475f5d444c8e1900b88cab1482aa7b9a742894d9f15619`
- 环境：使用官方 `uv.lock` 安装依赖，Python 3.13.11

官方 overview 和以下三项分析均已成功运行：

```bash
cd external/TraceLab

uv run python artifacts/trace_facts/overview_summary/analyze.py \
  --db trace/syfi_coding_trace.duckdb

uv run python artifacts/session/session_internal_counts/analyze.py \
  --db trace/syfi_coding_trace.duckdb

uv run python artifacts/llm_generation/prefix_append_distribution/plot.py \
  --db trace/syfi_coding_trace.duckdb

uv run python artifacts/tool_calls/tool_latency_distribution/plot.py \
  --db trace/syfi_coding_trace.duckdb
```

数据集概况：

- 4,265 个 session，来自 43 位匿名用户；
- 357,161 个 LLM round，其中 Claude 140,338 个、Codex 216,823 个；
- 432,510 次工具调用；
- 观测时间范围：2025-09-23 至 2026-06-04；
- 总输入量 54.90B tokens，其中 52.56B 是 cached-read tokens；
- 总输出量 186.94M tokens，包括 reasoning tokens。

## 三、特征一：Session 长度和工作量呈现明显长尾

合并后的 trace 中，每个 session 平均包含 9.2 个 request，但中位数只有 1。P90 和 P99
分别达到 18 和 137 个 request。自主执行的 tool-initiated steps 差异更大：中位数为 15，
P90 为 135，P99 达到 1,107。每个 session 的工具调用数量中位数为 25，P99 达到 1,438。

这一特征与我们的调度问题直接相关。只观察当前 ready request，无法区分刚开始的短
session 和已经获得大量 GPU 服务的长 session。因此，跨调用保存 session-level attained
service 是有实际信息量的，而不是多余的元数据。

需要注意：这项分析只能说明 TraceLab 中存在适合比较 FCFS 与 PLAS 的工作负载异质性，
不能证明 PLAS 已经优于 FCFS。

主要复现输出：
`external/TraceLab/artifacts/session/session_internal_counts/session_internal_counts.md`。

## 四、特征二：大部分调用复用巨大 Prefix，少数大 Append 主导新 Token 工作量

在所有 round 中，cached prefix 长度的中位数为 118,656 tokens，而 newly appended input
的中位数只有 875 tokens。Overview 报告的总体 prefix hit rate 为 95.75%。也就是说，
典型 agent step 会复用一个非常大的累积上下文，只在其末尾增加少量新内容。

但是，append workload 本身高度偏斜。Append 不少于 10k tokens 的 round 只占 7.39%，
却贡献了全部 appended-token 工作量的 78.61%。因此，request 数量并不能很好地代表
实际模型服务量：少量 cache miss、cold prefill 或大上下文事件可能主导 prefill 开销。

这支持使用实际 attained service 作为 session-aware policy 的状态，而不是只累计已完成
request 的数量。它同时说明，在后续 replay 中需要保留 prefix 和 append token 长度，
不能只保留总输入长度。

主要复现输出：

- `external/TraceLab/artifacts/llm_generation/prefix_append_distribution/prefix_append_distribution.png`
- `external/TraceLab/artifacts/llm_generation/prefix_append_distribution/prefix_vs_append_sample.png`
- `external/TraceLab/artifacts/llm_generation/prefix_append_distribution/token_length_summary.csv`
- `external/TraceLab/artifacts/llm_generation/prefix_append_distribution/append_tokens_weighted_bins.csv`

## 五、特征三：Tool Delay 使 Session 反复离开并重新进入 Ready Set

单次工具调用的 effective latency 中位数为 0.28 秒，P90 为 13.61 秒，但其分布具有非常
明显的长尾。低于 1 秒的调用占所有正延迟调用的 60.91%，却只贡献总工具延迟的 0.55%；
至少持续 1 分钟的调用只占 3.97%，却贡献了 84.68% 的总工具延迟。

因此，一个 agent session 并不是持续向 GPU 提交请求的 backlog。它会在 GPU 服务和不可
预测的工具等待之间交替，并在工具执行完成后重新进入 ready queue。这正是 PLAS 需要在
inactive period 期间保留 session 累计服务量的原因；纯 request-local scheduler 会在下一
次调用到达时丢失该 session 之前已经获得过多少服务的信息。

主要复现输出：

- `external/TraceLab/artifacts/tool_calls/tool_latency_distribution/tool_latency_weighted_bins.png`
- `external/TraceLab/artifacts/tool_calls/tool_latency_distribution/tool_latency_by_tool.png`
- `external/TraceLab/artifacts/tool_calls/tool_latency_distribution/tool_latency_weighted_bins.csv`
- `external/TraceLab/artifacts/tool_calls/tool_latency_distribution/tool_latency_summary.csv`

## 六、这些结果能够说明什么

复现结果确认了与 proposed study 直接相关的三项工作负载特征：

1. 不同 session 包含的 dependent work 数量差异巨大；
2. 受上下文和 prefix cache 行为影响，不同调用的模型服务量高度异质；
3. tool wait 会使 session 反复离开并返回 engine 的 ready set。

这些特征说明，比较 request-local FCFS/MLFQ 和 session-aware PLAS 是有意义的。它们属于
workload characterization，而不是 scheduling experiment。在真正 replay trace 并比较调度
策略之前，不能声称 PLAS 改善了 latency、throughput 或 fairness。

## 七、建议的下一步

下一步应当从公开 trace 中选择一个具有代表性的 session 子集，并将每个 round 转换为
closed-loop replay event，同时保留：

- session ID 和 session 内部顺序；
- prefix、append 和 output token 长度；
- tool/inter-round delay；
- user-initiated 与 tool-result-initiated 的触发类型；
- context compaction 或输入长度下降事件。

在此基础上，先跑通单引擎 FCFS replay，再增加 PLAS 的跨请求 attained-service 状态，
最后比较 session completion time、TTFT、TPOT、throughput 和 fairness。
