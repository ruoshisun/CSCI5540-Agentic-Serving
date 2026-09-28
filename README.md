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
