# FCFS Replay 本地 Dry-Run 记录

## 一、项目背景

传统 LLM serving 系统通常把一次模型调用视为一个独立 request，并在当前 ready requests
之间进行调度。对普通聊天请求来说，请求完成通常就是用户可见目标；但 coding agent 的
一个用户任务会展开成一个长时间运行的 session：

```text
用户任务
  -> LLM round 0
  -> tool call / tool wait
  -> LLM round 1
  -> tool call / tool wait
  -> ...
  -> final round
```

同一 session 内的 round 存在依赖关系，后一轮只能在前一轮和对应工具调用完成后释放。
因此，单个 request 的延迟并不能完整代表 agent task 的完成速度；任意一轮的排队延迟都
会传播到后续所有 round，最终影响端到端 session completion time。

我们的项目研究一个具体问题：

> 当多个长时间运行的 agent session 共享同一个 LLM engine 时，只看当前 request 的
> 调度策略，与保留跨 request session 状态的调度策略，会如何影响完整 session 的完成
> 时间、token-level latency、吞吐量和公平性？

项目聚焦单个 logical engine 内部的 priority decision。Cross-instance routing、session
placement、KV cache 跨机器迁移和 model-parallel configuration 不属于当前核心范围。

## 二、需要比较的调度策略

### Request FCFS

FCFS（First-Come, First-Served）按照 ready request 的到达时间排序。一个 session 在等待
工具执行时会暂时离开 ready queue；当下一轮返回时，FCFS 将它视为一个新的 request，
不会记住该 session 此前已经获得过多少 GPU 服务。

FCFS 是合理且必要的 baseline，因为它简单、无需跨请求元数据，而且也是 vLLM 当前默认
支持的调度策略。

### Session PLAS

PLAS（Program-Level Attained Service）为每个 session 保存累计 model execution service。
当一个新的 round ready 时，优先选择累计服务量较少的 session。换句话说，PLAS 的排序
单位仍然是当前 ready work，但 priority 来自完整 session 的历史，而不是仅来自当前
request 的到达时间。

我们希望验证 PLAS 是否能够在高负载、session 深度差异较大、tool wait 高度变化的条件下：

- 降低 median/P95 session completion time；
- 降低长 session 的 normalized slowdown；
- 改善不同 session 之间的公平性；
- 同时量化它对 request TTFT、TPOT 和系统吞吐量可能产生的代价。

PLAS 不一定在所有条件下都优于 FCFS。低负载时几乎没有排队，两种策略可能没有明显
差别；如果 PLAS 改善 session completion time，却恶化部分 request 的 TTFT，这也是需要
报告的真实 trade-off。

## 三、为什么需要 Trace Replay

直接运行真实 coding agent 会引入不可控因素：模型可能生成不同工具调用、工具结果可能
变化、任务本身也难以重复。Trace replay 的目的，是在相同的 workload 下比较不同调度
策略。

TraceLab replay 保留下列 serving-side workload shape：

- session ID 和 session 内 round 顺序；
- cached prefix length；
- newly appended input length；
- target output length；
- session arrival time；
- 每轮结束后的 tool/user wait。

Prompt 内容使用 synthetic token corpus 构造，不重放原始私人内容。这样可以固定请求大小、
依赖关系和等待时间，同时让 FCFS 与 PLAS 接收完全相同的输入。

FCFS replay 在整个项目中的作用是建立第一个可复现 baseline。只有先确认 trace 能被正确
转换、session dependency 能被保持、请求不会超过模型 context limit，后续的 FCFS/PLAS
性能对比才可信。

## 四、本次 Dry-Run 想验证什么

本次本地 dry-run 不运行模型，也不测性能。它只验证实验管线的结构正确性：

1. 官方 DuckDB 能否转换成 replay CSV；
2. Rust runner 能否正确解析 session 和 round；
3. session 内 round 是否保持顺序；
4. prefix、append、output 和 tool wait 是否能被保留；
5. 不同 context limit 下有多少完整 session 可以合法 replay；
6. 在 GPU 实验前还缺少哪些 workload-shaping 步骤。

因此，这里的“成功”表示 workload pipeline 已经跑通，不表示 FCFS 性能好，也不表示 PLAS
优于 FCFS。

## 五、执行状态

TraceLab 官方 Rust `session_runner` 已在本机成功编译，并完成以下 dry-run：

1. 仓库自带的 3-session 示例；
2. 公开 TraceLab DuckDB 导出的完整 4,281-session workload；
3. 32K、64K 和 128K 三种 context limit 检查。

Dry-run 不连接 vLLM、不加载模型，也不使用 GPU。`replay` summary 中所有 latency 和
success 字段为 0/null 是预期行为；这一阶段只验证 workload 解析和上下文约束。

## 六、构建与验证

- Rust：stable 1.99.1，Apple Silicon minimal toolchain；
- Release binary：`external/TraceLab/replay/target/release/session_runner`；
- `cargo build --release --locked`：通过；
- `cargo test --locked`：通过（当前 upstream crate 没有定义单元测试，结果为 0 tests）；
- 官方小样例：3 sessions、8 rounds，无 32K context overflow。

## 七、真实 Trace 导出

使用官方 exporter：

```bash
cd external/TraceLab

uv run python artifacts/trace_facts/csv_export/convert.py \
  --db trace/syfi_coding_trace.duckdb \
  -o replay/results/coding_trace.csv
```

导出结果：

- 357,161 个 round；
- 4,281 个 replay session；
- 3,800 个包含 context compaction 的 session；
- 累计 tool wait 约 6,055,822.8 秒；
- 使用了 431,158 条有效 tool latency；
- 566 条 tool latency 缺失，0 条为负值；
- CSV 大小 12 MB；
- CSV SHA-256：`f09b79435bcba218a0aeac26784d0b95cb2270e4d16907bbcbcdb649f5029c5c`。

这里的 4,281 个 replay session 与 overview 的 4,265 略有不同，是因为 exporter 使用
`(project, session_file, session_id)` 作为 session key，避免把重复的 `session_id` 错误合并。

## 八、Context Limit 检查

完整 workload 的极值：

- 最大 prompt length：999,888 tokens；
- 最大 `prompt + target output`：1,006,146 tokens；
- 最大单轮 target output：64,000 tokens。

| Context limit | Prompt 超限 rounds | Prompt + output 超限 rounds | 完整可容纳 sessions | 这些 sessions 的 rounds |
|---:|---:|---:|---:|---:|
| 32,768 | 330,225 | 330,697 | 956 | 5,637 |
| 65,536 | 277,756 | 278,618 | 2,031 | 24,310 |
| 131,072 | 167,718 | 168,520 | 3,189 | 64,640 |

这说明不能把整个 TraceLab workload 直接送入常见 32K/128K 模型。GPU 实验必须选择
整个 session 都满足 context limit 的子集，不能只删除 session 中的个别超限 round，否则
会破坏 closed-loop dependency 和 session completion time 的含义。

Upstream runner 当前 dry-run 只报告第一个 `prompt_len` overflow，不检查
`prompt_len + output_len`。表中的第二列超限统计由本地额外检查得到，GPU workload 应采用
更严格的 `prompt + target output <= max_model_len` 条件。

## 九、已补齐正式 GPU Run 前的本地管线

官方 exporter 生成的 CSV 不包含 `arrival_time`，runner 会把缺失值默认为 0。因此，直接
使用官方 CSV 会让所有 session 同时到达。我们新增了三个不依赖 GPU 的工具，补齐正式
replay 前后的可复现性和正确性检查：

1. `scripts/prepare_replay_workload.py`：按完整 session 过滤 context overflow，以固定 seed
   在 provider、session depth 和 context-size strata 之间平衡采样，并生成 Poisson/constant
   arrival timeline；
2. `scripts/validate_replay_workload.py`：严格检查 `prompt + target output`、round 连续性、
   最后一轮 tool wait、arrival 顺序、prefix transition，以及 CSV 与 manifest 的哈希和计数；
3. `scripts/analyze_replay_results.py`：从 runner JSONL 计算 session JCT、request TTFT/TPOT、
   throughput、normalized slowdown 和 Jain fairness，并按 session depth/context 分组。

因此，当前剩余的硬依赖只有一块空闲 GPU 和独立启动的 vLLM；不需要 CPU mock server。

## 十、结果是否符合预期

| 问题 | 运行前预期 | 当前观察 | 判断 |
|---|---|---|---|
| Trace 是否包含多轮 dependent sessions？ | 应当包含从短 session 到很深 session 的长尾 | 成功导出 4,281 个 replay session 和 357,161 个 round | 符合预期，能够支持 closed-loop replay |
| Context 是否普遍增长并可能超过常规模型限制？ | 长 session 后期可能具有很大的 prefix | 最大 prompt 接近 1M tokens；32K 下只有 956 个完整 session 可用 | 符合预期，但说明必须按完整 session 筛选 |
| Tool wait 是否能在 replay 中保留？ | 每轮之后应保留真实工具等待 | 成功导出约 6.06M 秒累计 tool wait | 符合预期；正式实验会自然形成 session 离开/返回 ready set 的行为 |
| 官方 runner 是否能直接用于 baseline？ | 应能解析 trace 并完成 context validation | 样例及完整 workload 的 dry-run 均成功 | 基本符合预期 |
| 导出结果是否已经是正式 GPU workload？ | 仍可能需要 arrival-rate shaping | 当前 CSV 没有 `arrival_time`，所有 session 默认同时到达 | 不完全符合，需要增加可复现 arrival timeline |
| 当前结果能否证明 PLAS 优于 FCFS？ | Dry-run 不应产生调度性能结论 | 没有运行模型，也没有比较策略 | 尚未验证，这是后续 GPU 实验的问题 |

总体而言，结果符合本阶段的主要预期：TraceLab 数据可以进入官方 closed-loop runner，且
workload 确实具有长 session、大 context 和真实 tool wait。发现的 context overflow 和
arrival-time 缺失不是 FCFS 的负面结果，而是正式实验前必须解决的 workload construction
问题。

## 十一、后续 FCFS Baseline 的成功标准

当独立 GPU 可用后，FCFS baseline 至少需要满足：

1. vLLM 明确使用 `--scheduling-policy fcfs`；
2. 每个选中 session 的所有 round 都满足 `prompt + output <= max_model_len`；
3. session arrival process、随机种子、并发上限和模型配置被记录；
4. runner 实测 prefix-cache hit rate 与 planned hit rate 大致一致；
5. 所有策略使用完全相同的 workload CSV 和 engine configuration；
6. 能从 JSONL 计算 session completion time、TTFT、TPOT、throughput 和 fairness；
7. 至少重复多个 seed，避免把单次运行波动当作策略差异。

完成 FCFS baseline 后，才能实现 PLAS，并在相同条件下进行可归因的对照实验。

## 十二、生成文件

- `external/TraceLab/replay/results/coding_trace.csv`
- `external/TraceLab/replay/results/example_32k_summary.json`
- `external/TraceLab/replay/results/full_32k_summary.json`
- `external/TraceLab/replay/results/full_64k_summary.json`
- `external/TraceLab/replay/results/full_128k_summary.json`

## 十三、已生成的 128K GPU Workload

为了避免 Claude/Codex provider 比例和 session 长短分布被单一类别支配，先分别用官方
exporter 导出 provider CSV，再做分层采样：

```bash
python3 scripts/prepare_replay_workload.py \
  --input claude=external/TraceLab/replay/results/coding_trace_claude.csv \
  --input codex=external/TraceLab/replay/results/coding_trace_codex.csv \
  --output workloads/tracelab_128k_32s_seed0.csv \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json \
  --max-model-len 131072 \
  --num-sessions 32 \
  --seed 0 \
  --arrival-pattern poisson \
  --arrival-rate 0.5
```

实际生成结果：

- 32 sessions、659 rounds；
- Claude 17 sessions、Codex 15 sessions；
- 最大 `prompt + target output` 为 130,511，小于 131,072；
- Poisson arrival timeline 最后一个 session 在 93.126 秒到达；
- 总 target output 为 347,717 tokens；
- 总 trace-observed tool wait 为 3,295,405 ms（不同 session 会重叠等待）；
- workload SHA-256：`ae289259a7dca3cab59f9a1a5eb17de8ecaad9290adc1bf93a3fb854c59de94a`。

严格 validator 结果为 `valid: true`，0 个 context-overflow round。它还报告 625 次
compaction，以及 2 次 prefix extension；后者不是结构错误，官方 runner 会为 trace 中
不可见的新增 prefix 合成 token。

随后再次把生成结果交给官方 Rust runner dry-run，成功解析为同样的 32 sessions 和 659
rounds。这同时验证了本地 workload builder 的输出与官方 runner schema 兼容。

## 十四、指标定义与使用方式

GPU run 后执行：

```bash
python3 scripts/analyze_replay_results.py \
  --log results/fcfs.jsonl \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json \
  --summary results/fcfs.metrics.json \
  --sessions-csv results/fcfs.sessions.csv \
  --requests-csv results/fcfs.requests.csv
```

其中：

- session JCT：从该 session 的计划 release time 到最后一轮完成；因此包含 admission/queue
  waiting、model execution、session 内 tool wait；
- TTFT：官方 runner 从 HTTP request 发出到首 token 的实测时间；
- TPOT：`(server duration - TTFT) / (actual output tokens - 1)`；
- throughput：成功 request、完成 session 和实际 output token 除以整个 run wall time；
- normalized slowdown：并发 run 的 JCT 除以同一 session 在 isolated reference run 中的
  active duration；需要额外传入 `--isolated-log`；
- fairness：对每个 session 的 inverse slowdown 计算 Jain index，越接近 1 表示越均衡。

必须强调：没有 isolated log 时，脚本仍会生成 JCT、TTFT、TPOT 和 throughput，但
normalized slowdown 和 Jain fairness 会保留为空，而不会伪造 baseline。

## 十五、自动化验证

本地新增 3 个标准库单元测试，覆盖：

1. 固定 seed 的 workload 字节级可复现、完整 session context 过滤和 arrival timeline；
2. 严格 `prompt + output` overflow 与最终 tool wait 错误检测；
3. 合成 runner JSONL 上的 JCT、TTFT、TPOT、throughput、slowdown 和 fairness 数值。

运行方式：

```bash
PYTHONPYCACHEPREFIX=/tmp/tracelab-pycache \
  python3 -m unittest discover -s tests -v
```

当前 3/3 tests 通过。测试只构造小型 CSV/JSONL fixture，不运行任何 mock server。
