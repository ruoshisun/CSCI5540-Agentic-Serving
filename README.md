# Revisiting Intra-Engine Scheduling for Long-Horizon Agentic Workloads

CSCI 5540 course project, Group 6. We implemented request-level FCFS and MLFQ,
session-level PLAS, and two oracle SRPT references on a shared vLLM engine. The
replay client drives dependent calls using workloads derived from TraceLab
coding-agent sessions.

## Run the analysis on a CPU

Clone the repository and run these commands from its root on macOS or Linux
with Python 3.9 or newer. The validator and analysis scripts use the Python
standard library. The test suite uses `httpx` for replay protocol tests.

```bash
git clone https://github.com/ruoshisun/CSCI5540-Agentic-Serving.git
cd CSCI5540-Agentic-Serving
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
python scripts/launch_dram_sweep.py
python3 scripts/validate_replay_workload.py \
  --trace workloads/tracelab_128k_32s_seed0.csv \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json --max-model-len 131072

run=results/offload-all-gpu0-20261129-02
review_dir="$(mktemp -d)"
python3 scripts/archive_results.py restore --destination "$review_dir" \
  --prefix "$run/fcfs/replay.jsonl"
python3 scripts/analyze_replay_results.py \
  --log "$review_dir/$run/fcfs/replay.jsonl" \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json \
  --summary "$review_dir/summary.json" \
  --sessions-csv "$review_dir/sessions.csv" --requests-csv "$review_dir/requests.csv"
```

The vLLM integration tests skip when vLLM is absent. The sweep preview lists nine
cells and reports `"launched": false`. The validator reports 32 sessions and 659 rounds. The analyzer reports 659
requests and 32 completed sessions. Run `python3 scripts/archive_results.py verify`
to check the archived objects against their SHA-256 digests.

## Results

Mean session completion time (minutes) on the 32-session, 659-call workload:

| KV offload coverage | FCFS | MLFQ | PLAS |
| --- | ---: | ---: | ---: |
| Prompt only | **26.56** | 33.19 | 29.64 |
| Prompt and decode | 28.98 | 38.20 | **22.61** |

FCFS had the lowest mean session completion time with prompt-only offload,
and PLAS led when offload included decode KV. On the separate 10-session DRAM
sweep, MLFQ recomputed 124,165, 97,662 and 11 prompt tokens at 8, 32 and 128 GiB,
respectively. Each policy and configuration has one recorded run.

The [result tables](artifacts/readable/) contain per-policy measurements and
recovery counters. The [archive index](artifacts/latest.json) identifies the
snapshot used to restore the raw experiment logs.

## Code and experiment inputs

| Directory | Contents |
| --- | --- |
| [agentic_serving/](agentic_serving/) | Schedulers, policy state, replay client, and telemetry |
| [scripts/](scripts/) | Workload preparation, experiment runners, analysis, and archive tools |
| [tests/](tests/) | Policy, replay, experiment, and vLLM integration tests |
| [workloads/](workloads/) | Replay CSVs and provenance manifests |
| [configs/](configs/) | Scheduler settings and the recorded DRAM sweep plan |
| [reproducibility/](reproducibility/) | vLLM revision, local KVSim changes, and environment records |

The reference setup used one NVIDIA A800 80 GB GPU, Llama-3.1-8B-Instruct in BF16,
and 48 GiB of GPU KV cache. To generate fresh measurements, use the
[GPU build and run guide](reproducibility/GPU.md). The committed
workloads use TraceLab v0.0.1 at revision `5c6550b0d08beff983e9159fe2575e7a2334c8c1`.

The [project notes and original proposal](docs/) are in `docs/`. Build the
proposal with `(cd docs/proposal && latexmk main.tex)`.
