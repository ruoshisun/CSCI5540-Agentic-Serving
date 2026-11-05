# Revisiting Intra-Engine Scheduling for Long-Horizon Agentic Workloads

Course project for CSCI 5540: Machine Learning Systems.

## Research question

How does the choice between request-local and session-aware intra-engine
scheduling affect end-to-end completion time and token-level latency for
long-horizon agents with dependent calls and growing contexts?

The core comparison includes request-level FCFS and MLFQ, session-level PLAS,
and request- and session-level oracle SRPT references. All policies use the same
chunked-prefill and memory configuration. The evaluation targets one logical
engine serving an open 7B--8B model on one or two GPUs of roughly A800-class
capability and replays a context-length-compatible subset of the TraceLab
coding-agent trace. Cross-instance routing is outside the core scope.

## Proposal

The proposal is written in LaTeX and is intended to be edited in VS Code with
the LaTeX Workshop extension.

Build it with:

```bash
latexmk main.tex
```

Remove generated build files with:

```bash
latexmk -c main.tex
```

## TraceLab replay handoff

The reproducible local pipeline lives in `scripts/`; the generated 128K,
32-session workload and its provenance manifest live in `workloads/`. Large
upstream data, Python environments, and Rust build products are intentionally
not committed.

Clone the exact TraceLab revision used for the current results:

```bash
git clone https://github.com/uw-syfi/TraceLab.git external/TraceLab
git -C external/TraceLab checkout 5c6550b0d08beff983e9159fe2575e7a2334c8c1
cd external/TraceLab
uv sync
curl -L --fail -o trace/syfi_coding_trace.duckdb \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.duckdb
cargo build --release --locked --manifest-path replay/Cargo.toml
cd ../..
```

Verify the committed workload and local tools without a GPU or mock server:

```bash
python3 scripts/validate_replay_workload.py \
  --trace workloads/tracelab_128k_32s_seed0.csv \
  --manifest workloads/tracelab_128k_32s_seed0.manifest.json \
  --max-model-len 131072

PYTHONPYCACHEPREFIX=/tmp/tracelab-pycache \
  python3 -m unittest discover -s tests -v
```

The current findings, experiment rationale, metric definitions, and GPU-run
handoff are documented in `tracelab_workload_analysis.md` and
`fcfs_replay_dry_run.md`.
