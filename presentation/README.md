# Figures for the course presentation

These figures describe the completed 32-session, 659-call comparisons. Only FCFS,
MLFQ, and PLAS are shown. They use existing results and do not require a new run.
Each chart has PNG, PDF, and editable SVG versions under `figures/`.

## Finding 1: The Winning Policy Changes with KV Offload Coverage

For slide 8, use two independently placeable panels:

- Left: **[finding1_prompt_only_mean_jct.png](figures/finding1_prompt_only_mean_jct.png)**.
- Right: **[finding1_prompt_and_decode_mean_jct.png](figures/finding1_prompt_and_decode_mean_jct.png)**.

Both have identical canvas dimensions, axis limits (0–45 min), and policy colors.
They contain only axes, bars, and numerical labels, with a transparent background;
SVG and PDF versions are also available. Put the mode headings and explanations
in the slide editor. Reveal the right panel after discussing the unexpected
prompt-only result. Keep each panel at the same size when placing it on the slide.
The previous combined [finding1_mean_jct.png](figures/finding1_mean_jct.png)
remains available. The winning policy means the smallest **mean session completion
time among these three policies**, not the best policy for every latency metric.

| Offload coverage | FCFS | MLFQ | PLAS |
| --- | ---: | ---: | ---: |
| Prompt-only: mean session completion time (min) | **26.56** | 33.19 | 29.64 |
| Prompt + decode: mean session completion time (min) | 28.98 | 38.20 | **22.61** |
| Prompt-only: whole-workload completion time (min) | **74.01** | 97.50 | 81.05 |
| Prompt + decode: whole-workload completion time (min) | 78.44 | 109.13 | **70.87** |

Suggested slide takeaway:

> PLAS has 11.6% higher mean session completion time than FCFS with prompt-only
> offload, but 22.0% lower with prompt + decode offload.

### Suggested progressive reveal

1. Initially show only the left panel under the heading **Prompt-only offload**.
   Optional slide annotation: **PLAS is 11.6% slower than FCFS.**

   > We started with the default setting of the native offloading connector.
   > Surprisingly, PLAS does not outperform FCFS: its average session completion
   > time is about twelve percent higher, even though PLAS was designed for agents.

2. Before revealing the right panel, introduce the configuration detail:
   **Default offload coverage: prompt KV only.**

   > We then inspected the cache configuration. In our vLLM version, the native
   > connector defaults to offloading only prompt KV to DRAM. KV produced during
   > decode is excluded from those stores. We therefore enabled offloading of
   > decode KV as well and reran the same workload and policies.

3. Reveal the right panel under **Prompt + decode offload**.
   Optional slide annotation: **PLAS reduces mean session completion time by 22.0%.**

   > Now the ranking reverses. PLAS finishes sessions twenty-two percent sooner
   > on average than FCFS. In this experiment, the benefit of the scheduling policy
   > depends on the offload coverage. Next, we look at the recovery work and batches
   > formed by these policies.

### Wording of the default setting

The verified default is **`offload_prompt_only=True` in the native
OffloadingConnector of our vLLM 0.28.0 checkout**, not a claim that vLLM has no
decode KV cache on the GPU. The offload scheduler caps the DRAM store frontier at
`num_prompt_tokens` in that mode. The experiment launcher explicitly sets this
option to `True` for the initial comparison and `False` for the rerun.

Source at the recorded vLLM revision `2cf0a6915ce544dc493a0990f2ea38d81601128a`:
[offload specification](https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/vllm/v1/kv_offload/base.py),
[offload scheduler](https://github.com/vllm-project/vllm/blob/2cf0a6915ce544dc493a0990f2ea38d81601128a/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py),
and [our launcher](../scripts/serve_experiment.py).
Describe the result as an observed ranking reversal after enabling decode KV
offload. It does not prove that decode recomputation alone caused the earlier
ranking; instrumentation differs between modes, and prompt recomputation under
PLAS stays near 1.2M tokens while batching also changes.

**[finding1_workload_wall_time.png](figures/finding1_workload_wall_time.png)** is
an alternative chart or a backup slide. For this metric, PLAS is 9.5% slower than
FCFS with prompt-only offload and 9.7% faster with prompt + decode offload. Do not
mix these percentages with the mean-session percentages.

## Finding 2: Preemption Introduces Recovery Work and Changes Batching

Use **[finding2_recovery_and_batching.png](figures/finding2_recovery_and_batching.png)**
to compare prompt recomputation and actual batching in both modes. Hatched bars
are prompt-only; solid bars are prompt + decode.

Suggested slide takeaway:

> Preemptive scheduling changes both recovery work and actual batching.

Suggested narration:

> We then look at what the engine actually executes. FCFS has no observed
> preemptions and no preemption-related prompt recomputation in these runs.
> MLFQ and PLAS both repeat computation, with much more repeated work under MLFQ.
> The policies also form different batches, even though the configured maximum is
> always four calls. For PLAS, prompt recomputation stays near 1.2 million tokens
> across the two modes, while the average batch grows from 2.37 to 3.05 calls.
> So the ranking reversal cannot be explained simply by saying that full offload
> eliminates prompt recomputation. We need to examine cache recovery and batching
> together.

Use **[finding2_full_offload_costs.png](figures/finding2_full_offload_costs.png)**
as an alternative second slide or a Q&A backup. It adds measured preemption
counts, generated-history recomputation, total DRAM reads, and execution windows
with no new logical progress, all for prompt + decode offload. Keep the oral
explanation focused on two or three rows if using this table in the main talk.

## Measurement definitions and limits

- All six runs finish 32 sessions and 659 calls, with 347,717 generated output
  tokens per run. Each policy starts with a fresh server and cache. GPU KV
  capacity is 48 GiB; DRAM KV capacity is 64 GiB. The fixed policy parameters are
  the same across modes.
- Session completion time is measured from the synthetic planned release to the
  last call's completion. It includes exported tool waits. Human think gaps are
  omitted; this is not the original user's elapsed session time.
- Batch size is `scheduled_call_steps / nonempty_model_steps`. It is a mean
  over steps, not time weighted, and is not a measurement of GPU utilization.
- Preemptions in the CSV and cost table are **total native request preemptions**
  in both modes. `policy_preemptions` separately counts priority-policy events.
  Prompt-only PLAS has 462 policy / 464 total, while prompt + decode has
  419 policy / 422 total. Do not mix these two scopes in a cross-mode table.
- Recomputed prompt tokens count repeated execution of earlier prompt positions
  within the same call. Prompt includes any prior-round output present in that
  call's input. Generated-history tokens in the backup table instead refer to
  positions generated within the current call. Repeated recoveries can count a
  token position multiple times.
- The prompt-only counters are reconstructed from per-step logs. Prompt + decode
  uses the newer aggregate recovery counters. Only prompt recomputation and the
  step-average batch size are compared across modes in the main second chart;
  the missing old-mode generated-history counters are left blank in the CSV,
  not set to zero. Prompt-only DRAM bytes and transfer durations are available
  from periodic native `server.log` metrics and are now included in the CSV.
  Load-job coverage is 100% for FCFS, MLFQ, and PLAS; store-job coverage is 99.51%,
  99.21%, and 100%, respectively. These are job-count coverage ratios, not byte
  coverage ratios. Prompt + decode uses final aggregate completed-transfer
  counters. The two collection paths should be disclosed in a cross-mode comparison.
- DRAM reads in the backup table include all completed loads, including ordinary
  prefix reuse and initial admissions. They are not all attributable to preemption.
  Transfer durations in the CSV can overlap computation and other transfers; do
  not add them to wall time as exclusive overhead.
- “All-call no-progress execution” sums nonempty model execution windows in which
  no participating call advances its computed-token or output high-water mark.
  It counts a batch window once, is not GPU idle time, and does not include every
  possible recovery cost.
- These are single-run observations, without confidence intervals. Instrumentation
  differs across modes; generated token strings can also differ across policies.
  Counts support a mechanism discussion but do not isolate the causal contribution
  of offload, batching, recovery, or queueing to the final runtime. In particular,
  do not claim that the ranking reversal proves reduced prompt recomputation.

## Data and regeneration

- [findings.csv](data/findings.csv): exact plotted values and additional counters.
- [evidence.json](data/evidence.json): values, definitions, settings, original
  server-local source paths, and their SHA-256 hashes. This small committed
  snapshot enables figure generation without access to the server's raw logs.
- Prompt-only run: `results/overnight-gpu0-20261127-09`.
- Prompt-only cost analysis: `results/scheduler-analysis-20261129/summary.csv`.
- Prompt-only native transfer analysis: `results/scheduler-analysis-20261129/transfer-costs.json`.
- Prompt + decode run: `results/offload-all-gpu0-20261129-02`.

With Python and Matplotlib installed:

```bash
# Render from the committed evidence snapshot; no raw logs or GPU required.
python3 scripts/plot_presentation_findings.py

# Render just the two independent panels for progressive reveal on slide 8.
python3 scripts/plot_presentation_findings.py --panels-only

# Refresh the snapshot from existing raw results, then render.
python3 scripts/plot_presentation_findings.py --refresh
```

The script only reads completed result files and writes presentation artifacts.
It does not start experiments or contact a vLLM server.

## Choosing cost evidence for the next finding slide

Both modes provide prompt recomputation, preemption counts, mean batch size, and
DRAM traffic. Only prompt + decode has the new generated-history recovery counters
and the GPU/DRAM admission breakdown. An omitted old value in an earlier exported
CSV did not mean the raw native logs lacked DRAM metrics.

| PLAS metric | Prompt-only | Prompt + decode |
| --- | ---: | ---: |
| Total native preemptions | 464 | 422 |
| Policy-triggered preemptions | 462 | 419 |
| Prompt tokens recomputed | 1,196,926 | 1,180,414 |
| DRAM reads (GiB) | 1,399.2 | 558.3 |
| Summed DRAM load-operation durations (s) | 61.0 | 24.3 |
| Mean scheduled calls / nonempty step | 2.37 | 3.05 |
| All-call no-progress execution windows (s) | 6.9 | 15.1 |

Two useful measurements for paired plots are **prompt recomputation** and **total
DRAM reads**, each comparing all three policies under both modes. Add the PLAS
batch-size change as a short annotation. PLAS's total DRAM reads fall by 60.1%,
but its prompt recomputation falls by only 1.4%, and its all-call no-progress
windows increase. Thus, do not claim all forms of recovery cost decrease, or that
we have measured a reduction in decode recomputation across modes. “Acceptable”
means the observed end-to-end result beats FCFS despite the remaining overhead;
it is not an independently measured universal preemption-cost threshold.

Possible slide takeaway:

> PLAS still incurs recovery work, but with decode KV offloading it shows less
> DRAM read traffic, larger batches, and a better end-to-end trade-off.

## Writing and Q&A references

- [Full experiment report](../REPORT.md): all completed runs, hardware, sampling,
  cache modes, latency/cost tables, capacity sweep, and limitations.
- [Discussion and Q&A](../DISCUSSION.md): policy examples, queue thresholds,
  initial-level saturation, tool-wait semantics, tuning ideas, and defensible claims.
- [Related work](../RELATED_WORK.md): original systems' overhead optimizations
  and hierarchical-cache research; distinguish measurement from online cost modeling.
- `data/evidence.json` also records prompt + decode initial queue distributions
  reconstructed from arrival and finish events. These are admission counts, not
  time spent in each queue, and do not include later demotions or aging promotions.

The key ranking reversal concerns **mean session completion time and workload
wall time**. PLAS's median TTFT and TPOT already beat FCFS with prompt-only;
do not say those metrics show the same reversal. Full metric values are in the
report and committed CSV; no additional GPU experiment is needed to read them.
