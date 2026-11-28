#!/usr/bin/env python3
"""Prepare a deterministic complete-session pilot and DRAM sweep plan; CPU only."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random

from prepare_replay_workload import assign_arrivals
from replay_common import context_bin, depth_bin, load_replay_csv, sha256_file
from validate_replay_workload import validate

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SOURCES = (
    "agentic_serving/scheduler.py", "agentic_serving/telemetry.py",
    "agentic_serving/policies.py", "agentic_serving/plas.py", "agentic_serving/replay.py",
    "scripts/serve_experiment.py", "scripts/replay_experiment.py",
    "scripts/overnight_experiments.py", "scripts/offload_comparison.py",
    "scripts/telemetry_summary.py", "scripts/analyze_replay_results.py",
    "scripts/replay_common.py", "scripts/validate_replay_workload.py",
)


def select_sessions(items, count=10, max_depth=32, seed=0):
    """Equal source quotas, context round-robin; never consult measured outcomes."""
    providers = sorted({s["source"] for s in items})
    if count <= 0 or count % len(providers):
        raise ValueError("Session count must be positive and divisible by provider count")
    rng = random.Random(seed)
    chosen = []
    for provider in providers:
        groups = defaultdict(list)
        for item in items:
            if item["source"] == provider and item["depth"] <= max_depth:
                groups[context_bin(item["max_total_len"], 131072)].append(item)
        quota = count // len(providers)
        if sum(map(len, groups.values())) < quota:
            raise ValueError(f"Not enough complete sessions for {provider}")
        for key in sorted(groups):
            rng.shuffle(groups[key])
        keys = sorted(groups)
        rng.shuffle(keys)
        # Keep the rotation stable even as individual bins are exhausted.
        while quota:
            for key in keys:
                if groups[key] and quota:
                    chosen.append(groups[key].pop())
                    quota -= 1
    return chosen


def prepare(trace, manifest, output_base, plan_path, prerequisite, seed=0,
            count=10, max_depth=32, capacities=(8, 32, 128)):
    if (not capacities or len(set(capacities)) != len(capacities)
            or any(type(c) is not int or c <= 0 for c in capacities)):
        raise ValueError("DRAM capacities must be distinct positive integer GiB values")
    source = json.loads(manifest.read_text())
    if not validate(trace, 131072, manifest)["valid"]:
        raise ValueError("Source workload/manifest validation failed")
    chosen = select_sessions(source["sessions"], count, max_depth, seed)
    selected = {s["session_id"]: s for s in chosen}
    all_sessions = {s.source_session_id: s for s in load_replay_csv(trace, "pilot")}
    assigned = assign_arrivals([all_sessions[s["session_id"]] for s in chosen],
                               "poisson", 0.5, seed)
    csv_path = output_base.with_suffix(".csv")
    manifest_path = output_base.with_suffix(".manifest.json")
    for path in (csv_path, manifest_path, plan_path):
        if path.exists():
            raise ValueError(f"Refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    sessions = []
    with csv_path.open("x", newline="") as stream:
        fields = ["session_id", "arrival_time", "round_idx", "prefix_len", "input_len",
                  "output_len", "tool_wait_after_ms"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for session, arrival in assigned:
            sid = session.source_session_id
            for row in session.rounds:
                writer.writerow({"session_id": sid, "arrival_time": f"{arrival:.6f}",
                                 "round_idx": row.round_idx, "prefix_len": row.prefix_len,
                                 "input_len": row.input_len, "output_len": row.output_len,
                                 "tool_wait_after_ms": f"{row.tool_wait_after_ms:.6f}"})
            sessions.append({**selected[sid], "parent_arrival_time_ms": selected[sid]["arrival_time_ms"],
                             "arrival_time_ms": arrival})
    # Retained-history branches can leave stale cache entries; this is an upper
    # bound on visible newly introduced token positions, not simultaneous occupancy.
    visible_new_tokens = 0
    for session, _ in assigned:
        previous = 0
        for row in session.rounds:
            visible_new_tokens += max(0, row.prefix_len - previous) + row.input_len + row.output_len
            previous = row.total_len
    stats = {
        "sessions": len(sessions), "rounds": sum(s["depth"] for s in sessions),
        "source_counts": dict(Counter(s["source"] for s in sessions)),
        "depth_counts": dict(Counter(depth_bin(s["depth"]) for s in sessions)),
        "context_counts": dict(Counter(context_bin(s["max_total_len"], 131072) for s in sessions)),
        "max_total_len": max(s["max_total_len"] for s in sessions),
        "max_arrival_time_ms": max(s["arrival_time_ms"] for s in sessions),
        "total_output_tokens": sum(s["total_output_len"] for s in sessions),
        "total_tool_wait_ms": sum(s["total_tool_wait_ms"] for s in sessions),
        "max_single_tool_wait_ms": max(row.tool_wait_after_ms for s, _ in assigned for row in s.rounds),
        "sum_session_max_context_kv_gib": sum(s["max_total_len"] for s in sessions) / 8192,
        "visible_introduced_tokens_kv_upper_bound_gib": visible_new_tokens / 8192,
        "kv_size_assumption": "Llama-3.1-8B BF16 TP1: 128 KiB/token; these are bounds/proxies, not observed peaks.",
    }
    pilot = {
        "schema": "tracelab-gpu-workload-v1", "parent_workload_sha256": sha256_file(trace),
        "parameters": {"max_model_len": 131072, "seed": seed, "num_sessions": count,
                       "max_session_rounds": max_depth,
                       "sampling": "equal_provider_context_round_robin_complete_sessions",
                       "arrival_pattern": "poisson", "arrival_rate_sessions_per_second": 0.5},
        "output": {**stats, "sha256": sha256_file(csv_path)}, "sessions": sessions,
        "limitations": f"Small coverage pilot, restricted to <={max_depth}-round candidates from the existing 32 sessions; not an unbiased population sample.",
    }
    manifest_path.write_text(json.dumps(pilot, indent=2, sort_keys=True) + "\n")
    report = validate(csv_path, 131072, manifest_path)
    if not report["valid"]:
        raise ValueError(report["errors"])
    reference = prerequisite / "run-config.json"
    settings = json.loads(reference.read_text())
    # Freeze the exact calibrated policy parameters, never load old oracle profiles.
    parameters = json.loads((prerequisite / "scheduler.json").read_text())
    if parameters.get("profile_path"):
        raise ValueError("Online sweep cannot load oracle profiles")
    cells = [{"name": f"dram_{int(c):03d}g_{p}", "cpu_kv_gib": c, "policy": p}
             for c in capacities for p in ("fcfs", "mlfq", "plas")]
    random.Random(seed).shuffle(cells)
    plan = {
        "schema": "dram-capacity-sweep-v1", "trace": str(csv_path.resolve()),
        "manifest": str(manifest_path.resolve()), "workload_sha256": sha256_file(csv_path),
        "manifest_sha256": sha256_file(manifest_path),
        "prerequisite": str(prerequisite.resolve()),
        "source_hashes": {f: sha256_file(ROOT / f) for f in ENGINE_SOURCES},
        "fixed_scheduler_config": parameters, "sampling": pilot["parameters"],
        "workload_summary": stats, "capacities_gib": list(capacities), "cells": cells,
        "settings": {k: settings[k] for k in (
            "model", "gpu_kv_gib", "max_model_len", "max_seqs", "batch_tokens",
            "chunk_tokens", "wait_scale", "enforce_eager", "offload_mode", "telemetry",
        )},
        "policy_timeout": 1800, "startup_timeout": 1200,
        "note": "Explicit launch tomorrow only; no waiting daemon or GPU work is created by preparation. Fixed randomized order, fresh server/cache per cell. No cross-cell result/profile reuse.",
    }
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT / "workloads/tracelab_128k_32s_seed0.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "workloads/tracelab_128k_32s_seed0.manifest.json")
    parser.add_argument("--output-base", type=Path, default=ROOT / "workloads/tracelab_128k_10s_dram_seed0")
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/dram_sweep_10s.json")
    parser.add_argument("--after", type=Path, default=ROOT / "results/offload-all-gpu0-20261129-02")
    parser.add_argument("--num-sessions", type=int, default=10)
    parser.add_argument("--max-session-rounds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dram-gib", type=int, nargs="+", default=[8, 32, 128])
    args = parser.parse_args()
    plan = prepare(args.trace, args.manifest, args.output_base, args.plan, args.after,
                   args.seed, args.num_sessions, args.max_session_rounds, args.dram_gib)
    print(json.dumps({"plan": str(args.plan), "workload": plan["workload_summary"],
                      "cells": plan["cells"], "launched": False}, indent=2))


if __name__ == "__main__":
    main()
