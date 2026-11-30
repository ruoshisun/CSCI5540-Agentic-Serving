# 抢占什么时候值得：讨论、证据与报告写法

更新：2026-11-30。用于课程报告和 Q&A；实验设置、完整数字和数据血缘以
[REPORT.md](REPORT.md) 为准；论文机制与版本见 [RELATED_WORK.md](RELATED_WORK.md)。
本文件记录已测现象、可能解释和待验证方向，不把讨论中的猜想写成实验结论。

## 1. 课题为什么重要，我们实际做了什么

LLM serving 调度同时影响用户等待和系统效率：用户关心整个 agent task 什么时候完成，
系统关心 GPU 有多少执行转化为新进度。优先让短工作执行可以减少阻塞，但恢复被抢占
请求所需的 KV 传输、重算和 batch 变化会影响收益。

长上下文 agent 让这两方面更紧密地耦合：一个 session 有多次依赖调用；上下文通常很长；
两次调用之间先发生暂停，后续调用再尝试复用历史。暂停不是因为复用缓存，复用也不是
暂停的原因。暂停期间，历史 KV 可能留在 GPU、保存在 DRAM，或已被驱逐。

**项目贡献是复现与测量：** 在同一 vLLM 0.28.0 后端改编 FCFS、MLFQ、PLAS，另有两种
oracle SRPT 参考；用真实编码 agent 的长度与工具等待元数据重放；改变 KV offload
coverage，并做小规模容量对照；记录重算、传输、命中与 batching。
尚未实现新的成本感知调度器，也没有完整复现 FastServe/Agentix 的系统优化。

课堂可用定位：

> We reproduce existing scheduling policies on vLLM with long-context agent
> workloads, and examine when preemption pays off under different KV-cache settings.

## 2. 证据索引：哪些观点已经有数据

| 观点 | 现有证据 | 能支持到什么程度 |
| --- | --- | --- |
| 更好的优先级不保证更好的端到端结果 | prompt-only PLAS median JCT 21.03 vs FCFS 27.50 min，但 mean 29.64 vs 26.56、wall 81.05 vs 74.01 | 本次运行有指标取舍；不证明 session-aware 原则无效 |
| 防饥饿可能削弱服务历史信息 | 旧固定阈值 PLAS 3h仅完成350/659，3,739次策略抢占；改用W/S后完成659，462次策略抢占 | 支持实现诊断；旧run未完成，不能算完整加速比；短58-call对照没有测到加速 |
| 参数要匹配实际执行时间尺度 | 1s aging 的 MLFQ 部分run完成18/58且1,480次策略抢占；55.3s aging完成58且111次 | 过短aging会造成churn；未证明55.3s最优 |
| 缓存配置会改变策略胜负 | 三在线策略中，prompt-only FCFS mean JCT最低；prompt+decode PLAS最低 | 观察到排序翻转；没有独立分解全部原因 |
| 抢占次数不足以描述恢复成本 | 10-session MLFQ：8/32/128GiB抢占124/137/120，重算prompt124,165/97,662/11 | 相近次数对应很不同的恢复行为；尚未证明某次抢占应当被禁止 |
| 少重算不自动意味着高吞吐 | prompt-only PLAS物理prompt比FCFS少约2.26M，但batch均值2.37 vs 3.27，wall更长 | 需要一起看复用、传输、batch和队列；不能只用prompt计算量预测wall |

对应数据：[五策略汇总](artifacts/readable/analysis/summary.csv)、
[修复证据与限制](REPORT.md#10-修复与小规模实验能支持什么)、
[两模式六组可比数据](presentation/data/findings.csv)、
[九组容量结果](artifacts/readable/dram-sweep/sweep-comparison.csv)。

## 3. MLFQ 与 PLAS：直观例子和机制

MLFQ 全称 **Multi-Level Feedback Queue**，PLAS 全称 **Program-Level Attained Service**。
两者都用多级优先队列；高优先级队列先服务，同级按入队顺序，低优先级通常有更长时间片。
离散队列同时表达服务分类和执行预算，设计理由不限于降低排序复杂度。
我们的实现仍会每步排序 ready work；没有做“连续 LAS vs 离散队列”的排序成本实测。

### 3.1 MLFQ 不是始终按 prompt 长度排序

本实现按完整 prompt 长度估计新调用的 prefill 成本，以 skip-join 选择初始队列。
随后按实际执行窗口消耗预算，耗尽则降级；prefill、decode、恢复重算都会消耗服务预算。
它并非只在 decode 时降级，也不读取未来输出长度。

示意参数 q=10ms、prefill slope=1ms/token：prompt=5 的 A 进 Q0，prompt=35 的 B 进 Q2。
A 用完 Q0 的10ms预算进Q1，再用20ms预算进Q2；同级排队顺序此时也会影响谁先执行。
只按原prompt排序不会表达A后来已消耗的这些服务。

### 3.2 PLAS 保留跨轮服务历史

A₁、A₂ 各已消耗1s；接下来 A₃ 比新 session 的 B₁ 先到。假设 A₃ 与 B₁ 的 prompt
长度相同、进入相同MLFQ初始队列，没有aging或恢复保护影响：

- MLFQ：两条call的服务账本都重新开始；A₃因先到先运行。
- PLAS：A₃继承A已经获得的2s服务；B₁继承0，更可能进入较高优先级并先运行。

这是简化例子，不是无条件运行顺序保证。是否真正抢占还取决于slot、batch容量、
队列级别和恢复保护；若可以放在同一batch，本实现保留resident calls。

### 3.3 为什么本次 PLAS 比 MLFQ 少抢占

可解释机制包括：长session的新call不会反复获得全新的最高优先级；较低队列有更长预算；
PLAS的W/S aging比MLFQ固定等待提升更少地把重工作推回队首。
但这是机制解释，**不是PLAS必定少抢占的定理**，也未分别做消融。

完整prompt+decode：MLFQ总抢占1,761、PLAS422；策略抢占分别1,741、419。
两者恢复重算prompt分别12.03M、1.18M；DRAM reads分别3,900.62、558.26GiB。
这些共同出现的差异支持讨论，但不能只用“PLAS抢占少”解释全部速度差异。

## 4. 当前队列阈值、原论文建议与调参机会

### 4.1 实际使用的规则

q=16.780742ms，16级，Q0最高；第i级时间片为q×2^i。
MLFQ新call初始级别为ceil(log₂(max(prompt_tokens×0.172879ms/q,1)))，裁剪到Q15。
PLAS按session已完成calls的累计服务进入区间[q(2^i−1),q(2^(i+1)−1))；
Q15接收所有超过最后边界的服务量。

| 队列 | 该级时间片秒 | PLAS新call初始累计服务区间秒 |
| --- | ---: | --- |
| Q0 | 0.01678 | [0, 0.01678) |
| Q8 | 4.296 | [4.279, 8.575) |
| Q9 | 8.592 | [8.575, 17.167) |
| Q10 | 17.183 | [17.167, 34.350) |
| Q11 | 34.367 | [34.350, 68.717) |
| Q12 | 68.734 | [68.717, 137.451) |
| Q15 | 549.871 | [549.855, ∞) |

48.8K prompt的冷prefill估计约8.44s，初始进Q9，**不是所有请求每16.8ms切换**。
100K约17.29s，初始进Q11。MLFQ的这个估计没有扣除实际GPU/DRAM命中；对高复用
agent可能偏保守。改为命中感知估计属于算法扩展，须单独标明。

PLAS新call在继承级别后，以该级完整预算开始，而不是扣去此前session服务在该区间
已用掉的残余；当前call耗尽预算后继续降级。服务量按整个batch执行窗口给每个参与call
记账，不能把各session的累计服务相加当作GPU总执行时间。

### 4.2 本次数据中是否有阈值饱和

从prompt+decode已完成run的arrive/finish事件和固定规则重建 **初始入队** 分布：

| policy | 初始队列：calls数 |
| --- | --- |
| MLFQ | Q6:19，Q7:24，Q8:105，Q9:239，Q10:235，Q11:37 |
| PLAS | Q0:32，Q6:1，Q7:3，Q8:4，Q9:27，Q10:38，Q11:67，Q12:77，Q13:89，Q14:81，Q15:240 |

PLAS有240/659=**36.4%**的新call直接进入最低Q15；该级内更细的历史差异被合并。
这说明增加级数值得测试，不证明增加级数一定更快：更强排序可能损害公平性或局部性。
这不是全程执行时间的队列分布，后续demotion与aging不在此表内。
精确分布、每session服务量、源事件SHA见
[evidence.json](presentation/data/evidence.json) 的`prompt_and_decode_queue_diagnostics`；
重建代码在 [plot_presentation_findings.py](scripts/plot_presentation_findings.py)。

### 4.3 原论文与本项目的时间尺度

FastServe §4.1给出按iteration时间设置基本quantum、几何增大的队列预算、prefill
profiling skip-join，以及与SLO相关的aging。它没有给出在本机TraceLab上最优的通用参数。
[FastServe正式论文](https://www.usenix.org/system/files/nsdi26-wu-bingyang.pdf)

本项目q来自隔离decode窗口中位数；prefill slope是隔离prefill总时间/总token。
MLFQ aging=55.312s，来自max(1s,20q,2×最长隔离prefill)；PLAS用W/S≥10，另保留
相同最小未执行间隔保护。beta=10和该保护是本项目设置，不宣称论文默认。
高负载执行窗口、长prefill、恢复和DRAM传输均可能与隔离decode处于不同时间尺度。

### 4.4 值得做但尚未做的调参

1. **把初始分档与运行预算分开。** 固定入队分类后，将运行budget乘1/2/4，观察减少切换
   是否足够改善。直接把q翻倍可能令MLFQ初始级别减一，实际q×2^level仍相同，不能简单
   当作“时间片翻倍”的干净实验。
2. PLAS 16 vs 20级，检查Q15饱和；明确是同时改变分类范围还是只改变执行预算。
3. 分别测试MLFQ aging（如55/110/220s）与PLAS beta（如5/10/20），不要一次改多项。
4. 固定保护时间或N步decode保护，作为缓存感知模型的低成本基线。
5. 重复运行、记录mean/P95 JCT、TTFT、吞吐、公平性和恢复成本；不能只挑最佳wall。

尚未跑这些实验，因此可以说“可能有调参空间”，不能承诺性能会提升很多。

## 5. tool wait、抢占、cache eviction 是不同事件

本项目的tool wait发生在当前LLM call**已经完成后**。客户端睡眠，session暂时没有
可执行call，不占running slot；下一轮ready后才提交。MLFQ/PLAS不会主动抢占一个
正在tool wait且根本不在engine中的call，也没有预测tool完成时刻或为其保留KV的专门规则。
PLAS在暂停后保留session已获服务信息，但不把tool wait计为服务或模型排队等待。

暂停期间，GPU可缓存该历史直到块被重新使用，DRAM副本也可能LRU驱逐。
**跨轮复用失败不是当前call被抢占；DRAM驱逐不是调度器选择了受害者；释放block引用
也不等于立即覆盖其内容。** 每一类事件要分别计数。

主workload单次最长tool wait420.216s；scale=1确实按墙钟等待，不快进。
不同session并行等待，所以全体wait之和不是重放wall；隔离profiling显式scale=0。
原始数据有human交互时间信息，但固定CSV exporter没有导出human-think gaps，
客户端也未重放这些间隔；原始global arrival改为合成Poisson。因此不应说完整保留了原始时间线。

## 6. prompt-only 与 prompt+decode：可恢复内容变了什么

两者GPU KV均48GiB、DRAM KV均64GiB，均启用GPU prefix caching和native offload。
区别是当前call的decode生成KV是否进入DRAM store eligible范围。
prompt-only仍会存prompt；此前call的output在下一call中变成prompt后，也可以被存储。
prompt+decode还可保存当前call已生成历史的完整块，受异步完成、块对齐和LRU限制。

例如输入60K、本轮已生成4K后被抢占，GPU历史随后被覆盖：prompt-only可能加载60K
再重建4K已知输出的KV；prompt+decode如果副本尚存，则能恢复更多历史。
重建旧输出KV不重新采样旧token。实际路径可以是GPU命中、DRAM部分加载、剩余部分
重算的组合，**当前没有按预测成本选择整请求“load还是recompute”**。

向DRAM写副本不会自动释放GPU空间。因此PLAS跨模式load从1,399.20降到558.26GiB，
不能解释成“decode卸载让GPU突然多出容量”。它还伴随访问顺序、重复恢复、batch等变化；
这是关联性证据。prompt重算仅下降1.38%，旧模式生成历史计数缺失，不能声称decode
重算具体减少多少。所有DRAM read包含普通prefix复用，FCFS无抢占也会读524.80GiB。

## 7. 与原论文效果不同，是否说明论文或实现有缺陷

至少需要分开四类差异：

| 差异 | 本项目情况 | 解释范围 |
| --- | --- | --- |
| workload | 真实coding trace的长上下文、跨轮依赖和实测tool waits；我们的平均完整prompt48.8K | 与原论文工作负载不同，不能单独确认为性能差异原因 |
| 系统 | vLLM0.28 native connector；未移植原系统全部swap、多步执行、主动预取、路由 | 这是统一后端上的policy reproduction，不是原系统复刻 |
| 参数/规则 | 本机profile、16级、aging保护；修复过过短aging和旧PLAS提升规则 | 历史失败中确有实现问题；最终未做全面调优 |
| 目标/负载 | 有限32-session cohort先到齐后drain；观察meanJCT等 | 与持续arrival/SLO吞吐曲线等不完全相同 |

原论文针对特定设置报告加速，不保证每一种agent trace、容量和cache策略都优于FCFS。
Agentix的BFCL workload平均prefill735.06 tokens（§6.1/Fig.11），但其prefill统计与我们的
完整prompt、tokenizer/cache口径未必相同，适合说明量级差异，不宜据此精确宣称66倍。
[Agentix正式论文](https://www.usenix.org/system/files/nsdi26-luo.pdf)

TraceLab v0.0.1 Table8的平均prefix+append：Claude194,361+8,479≈202.8K，
Codex116,623+5,283≈121.9K。我们的48.8K来自128K可容纳、再分层抽样的子集，
不能替代原总体平均。BFCL公开数据支持多轮工具调用，但不提供实测tool/human等待字段。
[TraceLab论文Table8](https://arxiv.org/html/2606.30560v2#S5.T8)、
[BFCLv3说明](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html)

## 8. 原论文怎样处理切换成本，我们能怎样表述缺口

**两篇原论文都意识到抢占/交换成本，不能写成完全没考虑。** FastServe配有主动KV搬运
和计算传输重叠；Agentix配有multi-step scheduling和批量连续swap。
它们的系统机制、实验测量与在线逐次抢占成本模型是不同层次。

Agentix §6.5/Fig.17拆分Execution/Scheduler/Swap/Wait时间；Fig.18比较swap操作数、
累计时间与性能。它测量了切换相关开销；其中swap操作数不等于逻辑抢占次数。
正文未给足CPU计时/CUDA events、同步与重叠归属细节，不能据论文声称复刻了其精确计时。
Algorithm1的主要优先级信号仍是program已获服务与等待比例，未写成按每个候选的
GPU/DRAM副本、预计驱逐和恢复成本，在线比较“继续执行 vs 立即抢占”的收益规则。
出处及测量位置见 [RELATED_WORK §5](RELATED_WORK.md#5-与我们现有基线的关系)。

适合报告的表述：

> Existing systems mitigate switching overhead, but attained-service priorities
> do not by themselves estimate the state-dependent cost of each preemption.
> Our results motivate joint scheduling and hierarchical KV-cache management.

多级队列、长时间片和multi-step减少切换频率属于启发式/执行优化；它们与当前缓存
副本是否存活的直接估计互补。不能说“多级队列不足，所以原算法一定失败”，也不能把
本项目未实现的原系统内存优化造成的差异全部归因于其priority rule。

## 9. 更精确的抢占成本收益模型：后续研究方向

一次抢占的有效成本至少要看：当前GPU可复用prefix、DRAM有效副本、未完成store/load、
完整块边界、等待期间被LRU驱逐的概率、缺失部分prefill重算、传输与计算可重叠多少，
以及额外store是否会挤掉其他session将要使用的KV。未来可扩展SSD/远端，当前未测。

收益要对应明确目标：TTFT改善、减少加权session JCT、提前完成call释放后继、或吞吐。
不能把priority数值、token数和秒数直接相减。若预测完整替代执行路径的JCT，恢复代价
已包含其中，不要再重复扣除。若使用局部收益代理，需要将成本转换到相同目标。

一个合理的验证顺序是：现有PLAS → 固定最短保护 → KV大小代理 → GPU/DRAM当前命中
估计 → 驱逐风险和预计恢复时间。固定backend/cache policy，逐项消融，最后才联合改
cache eviction；记录模型误差、决策耗时、被禁止的抢占和延迟短任务的代价。
同时保留防饥饿，避免大KV请求因“恢复贵”而长期占据GPU。

相关工作已经覆盖成本代理、层次缓存和联合优化，不能宣称无人研究DRAM或首次co-design。
我们的机会在于针对这个长上下文跨轮场景，验证哪些成本信息能改善具体决策。
完整候选模型、12组相关论文与版本见 [RELATED_WORK.md](RELATED_WORK.md)。

## 10. 答辩中优先讲清的限制

- **公平比较了什么？** 同一workload、参数、backend容量；每策略重启server；主实验每组
  一次。跨offload模式采集实现不同，没有完整因果消融或置信区间。
- **输入是真的文本吗？** 公开元数据驱动合成IDs、真实推理、保留部分真实生成历史；原始
  provider token计数被用作Llama长度，既不保证tokenizer语义对齐，也不评估任务正确率。
- **输出长度怎么相同？** max_tokens目标+ignore_eos，校验IDs/usage；在线调度不看目标
  长度决定优先级。greedy输出仍可因batch数值差异分叉，所以不保证跨策略逐token相同。
- **32个有代表性吗？** 完整session筛选+分层覆盖，不是总体比例抽样。10个pilot额外限制
  depth≤32，不能把其结果推广到最深sessions；没有截断入选session的轮次。
- **FCFS为什么有DRAM read？** 常规跨轮prefix reuse也会加载；本次无抢占不等于无缓存。
- **更快指什么？** mean/median/P95 JCT、TTFT、TPOT和drain可得不同排序；必须指明目标。
- **能量化全部抢占成本吗？** 能数tokens/bytes/完成传输时间/部分无进度窗口；不能把这些
  重叠的量相加为独占wall penalty，也没有每次抢占的反事实完成时间。
- **新增成本模型是否已提高性能？** 没有；这是依据复现实验提出、仍待实现验证的方向。
