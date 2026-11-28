# Revisiting Intra-Engine Scheduling for Long-Horizon Agentic Workloads

CSCI 5540 course project: request-local FCFS/MLFQ, session-aware PLAS, and
request/session oracle SRPT on one vLLM engine with TraceLab coding-agent replay.

## Report and results

**[实验总报告（中文）](REPORT.md)** describes workload selection, exact engine and
policy settings, implementation adaptations, complete results, debugging evidence,
ongoing experiments, limitations, and reproduction commands. It replaces the five
intermediate reports. `main.tex` / `main.pdf` remain the original proposal.

- [Completed five-policy comparison](artifacts/readable/analysis/summary.csv)
- [Plots](artifacts/readable/analysis/summary.png) / [PDF](artifacts/readable/analysis/summary.pdf)
- [Detailed evidence](artifacts/readable/analysis/evidence.json)
- [Per-session/request results](artifacts/readable/prompt-only/)
- [Full-offload validation and partial snapshot](artifacts/readable/prompt-and-decode/)
- [Snapshot inventory and capture time](artifacts/latest.json)

The completed 32-session / 659-round comparison used **prompt-only** CPU offload.
The prompt+decode rerun was still running at snapshot capture; those partial
results must not be mixed with completed timings. The prepared 10-session /
119-round DRAM sweep has **not** been launched.

## Offline access without the server

`artifacts/` contains deduplicated gzip objects and a path/SHA-256 inventory,
including original events/replay logs, profiles, failed runs, and frozen code.
About 3.48 GB of source files compress to about 101 MB of unique objects; no model,
Python environment binaries, upstream DuckDB, or JIT/uv caches are included.

```bash
python3 scripts/archive_results.py verify
python3 scripts/archive_results.py restore --destination restored
```

View CSV/JSON/figures directly without installing vLLM. Restoration needs only
Python's standard library and a fresh destination. See the report for selective
restore, analysis, and future snapshot refresh. This snapshot does not capture
results produced after its timestamp; they require a later export and push.

## Code and reproducibility

| Directory | Content |
| --- | --- |
| `agentic_serving/` | vLLM 0.28.0 scheduler subclasses, policy state, replay client, low-overhead telemetry |
| `scripts/` | workload preparation/validation, detached supervisors, analysis and archive utilities |
| `tests/` | policy, real vLLM scheduler, stream/parser, supervisor, sweep, and archive tests |
| `workloads/` | committed 32-session and 10-session CSVs with provenance manifests |
| `configs/` | development defaults and prepared DRAM sweep plan |
| `reproducibility/` | installed dependency list, model config, vLLM revision and pre-existing local patch |
| `artifacts/` | verified uploadable snapshot plus directly readable results |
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

Validate the committed workload without a GPU:

```bash
python3 scripts/validate_replay_workload.py \
  --trace workloads/tracelab_128k_32s_seed0.csv \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json --max-model-len 131072
python3 scripts/launch_dram_sweep.py  # preview only; no GPU or daemon
```

GPU launch commands and prerequisite guards are in [REPORT.md](REPORT.md).
Build the original proposal with `latexmk main.tex`.
