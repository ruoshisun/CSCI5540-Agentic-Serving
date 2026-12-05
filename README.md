# Revisiting Intra-Engine Scheduling for Long-Horizon Agentic Workloads

CSCI 5540 course project: request-local FCFS/MLFQ, session-aware PLAS, and
request/session oracle SRPT on one vLLM engine with TraceLab coding-agent replay.

## Quick start for grading (CPU)

Use Git and Python 3.9 or newer on macOS or Linux. Run the commands from the
repository root. The project code is Python and this workflow needs no compilation,
model download, TraceLab checkout, or GPU.

1. Clone and set up the test environment.

   ```bash
   git clone --branch codex/submission https://github.com/ruoshisun/CSCI5540-Agentic-Serving.git
   cd CSCI5540-Agentic-Serving
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements-cpu.txt
   ```

2. Run the scheduler policy, replay protocol, workload, and experiment pipeline tests.
   The vLLM integration tests skip when vLLM is absent. The workload validator should
   report `"valid": true` (32 sessions, 659 rounds), and the sweep preview should show
   nine cells and `"launched": false`.

   ```bash
   python -m unittest discover -s tests -v
   python scripts/validate_replay_workload.py \
     --trace workloads/tracelab_128k_32s_seed0.csv \
     --manifest workloads/tracelab_128k_32s_seed0.manifest.json --max-model-len 131072
   python scripts/launch_dram_sweep.py
   ```

3. Recompute request and session metrics from the recorded full-offload FCFS replay.
   This runs the same analyzer used by the benchmark and writes fresh CSV and JSON
   outputs. Expect 659 observed requests and 32 completed sessions.

   ```bash
   run=results/offload-all-gpu0-20261129-02
   review_dir="$(mktemp -d)"
   python scripts/archive_results.py restore --destination "$review_dir" \
     --prefix "$run/fcfs/replay.jsonl"
   python scripts/analyze_replay_results.py \
     --log "$review_dir/$run/fcfs/replay.jsonl" \
     --manifest workloads/tracelab_128k_32s_seed0.manifest.json \
     --summary "$review_dir/summary.json" \
     --sessions-csv "$review_dir/sessions.csv" --requests-csv "$review_dir/requests.csv"
   ```

The CPU workflow exercises the code and reanalyzes saved measurements. To generate
new inference measurements, follow the [GPU build and run guide](reproducibility/GPU.md).

## Report and results

**[实验总报告（中文）](REPORT.md)** describes workload selection, exact engine and
policy settings, implementation adaptations, complete results, debugging evidence,
limitations, and reproduction commands. It replaces the five
intermediate reports. `main.tex` / `main.pdf` remain the original proposal.

**[抢占成本与缓存管理相关工作（中文）](RELATED_WORK.md)** provides paper references,
the scope of existing methods, evidence from our DRAM sweep, and research questions
for the course report on cache-aware preemption and task progress.

**[机制讨论、参数与答辩参考（中文）](DISCUSSION.md)** records the evidence behind
the findings, MLFQ/PLAS examples, queue thresholds and tuning opportunities,
paper overhead measurements, replay limitations, and future research directions.
**[Presentation figures and exact data](presentation/README.md)** contains the
two independent offload panels, cost table, CSV, and reproducible plotting script.

- [Completed five-policy comparison](artifacts/readable/analysis/summary.csv)
- [Plots](artifacts/readable/analysis/summary.png) / [PDF](artifacts/readable/analysis/summary.pdf)
- [Detailed evidence](artifacts/readable/analysis/evidence.json)
- [Per-session/request results](artifacts/readable/prompt-only/)
- [Completed prompt+decode comparison and recovery counters](artifacts/readable/prompt-and-decode/)
- [Completed nine-cell DRAM sweep](artifacts/readable/dram-sweep/sweep-comparison.csv)
- [Snapshot inventory and capture time](artifacts/latest.json)

All three experiment groups are complete. Mean session completion time (minutes),
for the three online policies on 32 sessions / 659 calls:

| KV offload coverage | FCFS | MLFQ | PLAS |
| --- | ---: | ---: | ---: |
| Prompt-only | **26.56** | 33.19 | 29.64 |
| Prompt + decode | 28.98 | 38.20 | **22.61** |

The observed winner changes with KV offload coverage. These are single runs of
policy adaptations on a shared backend, not a reproduction of the papers' entire
systems or an isolated causal attribution. TTFT and TPOT have different rankings.
The 10-session / 119-call sweep also completed all nine cells (8/32/128 GiB DRAM).
MLFQ's preemption counts are similar across capacities, but prompt recomputation
falls from 124,165 / 97,662 tokens to 11 at 128 GiB; see the report for recovery data.

## Offline access without the server

`artifacts/` contains deduplicated gzip objects and a path/SHA-256 inventory,
including original events/replay logs, profiles, failed runs, and frozen code.
The November 30 snapshot archives 1,380 file paths: about 3.50 GB of source files
reference about 104 MB of deduplicated compressed objects. Old snapshots are retained. No model,
Python environment binaries, upstream DuckDB, or JIT/uv caches are included.

```bash
python3 scripts/archive_results.py verify
python3 scripts/archive_results.py restore --destination restored
```

View CSV/JSON/figures directly without installing vLLM. Restoration needs only
Python's standard library and a fresh destination. See the report for selective
restore, analysis, and future snapshot refresh. Both completed follow-up groups
are included. Future results require another export and push; a local commit
alone does not make files available on GitHub.

## Code and reproducibility

| Directory | Content |
| --- | --- |
| `agentic_serving/` | vLLM 0.28.0 scheduler subclasses, policy state, replay client, low-overhead telemetry |
| `scripts/` | workload preparation/validation, detached supervisors, analysis and archive utilities |
| `tests/` | policy, real vLLM scheduler, stream/parser, supervisor, sweep, and archive tests |
| `workloads/` | committed 32-session and 10-session CSVs with provenance manifests |
| `configs/` | development defaults and the completed DRAM sweep's fixed plan |
| `reproducibility/` | installed dependency list, model config, vLLM revision and pre-existing local patch |
| `artifacts/` | verified uploadable snapshot plus directly readable results |
| `presentation/` | slide figures, definitions, exact values, and source hashes |
| `results/` | original server-local runs; ignored by Git, retained on disk |

The model is Llama-3.1-8B-Instruct, BF16, GPU0 only, GPU KV 48 GiB. The exact
model revision and run-specific configuration are in the report. The existing
vLLM checkout has local KVSim edits; saved revision/patch records are needed in
addition to the project code. Model weights and compatible CUDA extensions must
be supplied separately. The dependency freeze is descriptive, not a portable lockfile.

TraceLab is pinned to `5c6550b0d08beff983e9159fe2575e7a2334c8c1`:

```bash
git clone https://github.com/uw-syfi/TraceLab.git external/TraceLab
git -C external/TraceLab checkout 5c6550b0d08beff983e9159fe2575e7a2334c8c1
# Public dataset: releases/download/v0.0.1/syfi_coding_trace.duckdb
```

### Replay timing scope

The replay retains per-session call dependencies and the exported
`tool_wait_after_ms`, using `wait_scale=1` in the main comparisons. The pinned
[TraceLab exporter](https://github.com/uw-syfi/TraceLab/blob/5c6550b0d08beff983e9159fe2575e7a2334c8c1/artifacts/trace_facts/csv_export/convert.py)
sums recorded tool wall latencies after each non-final round; it does **not**
export human think-time gaps. Our client therefore does **not** replay those
human gaps, and initial session arrivals are synthetic. This compresses omitted
idle intervals and can change contention and cache retention. Reported session
JCT measures the configured replay, not the original user's elapsed session time.
Summed tool durations also need not equal the wall-clock gap for parallel tools.
See [the report](REPORT.md#42-32-session-主-workload) for the timing limitations
and the distinction from BFCLv3's multi-turn evaluation data.

Build the original proposal with `latexmk main.tex`.
