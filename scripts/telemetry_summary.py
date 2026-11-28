"""Summarize bounded aggregate telemetry after replay, outside the serving path."""

import argparse
import csv
import json
from pathlib import Path


def summarize_telemetry(directory):
    engine = latest = None
    calls = []
    with (directory / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "engine":
                engine = event
            elif event["event"] == "telemetry":
                latest = event
            elif event["event"] == "finish":
                calls.append({"request_id": event["request_id"],
                              "session_id": event["session_id"], "round_idx": event["round_idx"],
                              **(event.get("counters") or {})})
    if not latest or engine.get("telemetry") != "aggregate-v1":
        raise ValueError("Aggregate telemetry missing")
    totals = latest["totals"]
    with (directory / "replay.jsonl").open() as stream:
        replay = [json.loads(line) for line in stream]
    execution = totals["execution_window_ms"]
    nonempty = totals["steps"] - totals.get("empty_steps", 0)
    report = {
        "schema": "offload-evidence-v1", "engine_signature": engine["engine_signature"],
        "totals": totals, "batch_sizes": latest["batch_sizes"],
        "batch_time_ms": latest["batch_time_ms"], "dram": latest["dram"],
        "expected_output_tokens": sum(r["output_len_target"] for r in replay),
        "finished_call_records": len(calls), "active_requests_at_last_snapshot": latest["active_requests"],
        "mean_nonempty_batch_size": totals["scheduled_call_steps"] / max(1, nonempty),
        "time_weighted_batch_size": totals["batch_size_time_integral_ms"] / max(1, execution),
        "instrumentation_cpu_ms": latest["instrumentation_cpu_ms"],
        "instrumentation_fraction_of_execution_windows": latest["instrumentation_cpu_ms"] / max(1, execution),
        "transfer_tail_pending_jobs": {
            d: totals.get(f"dram_{d}_jobs_scheduled", 0) - totals.get(f"dram_{d}_completed_jobs", 0)
            for d in ("load", "store")},
        "definitions": {
            "recomputed_tokens": "Executed positions below KV frontier saved before a preemption, split at original prompt length; includes repeated recovery of the same positions.",
            "history": "Generated token IDs within this call, excluding original prompt; previous-round outputs belong to the next round prompt.",
            "hits": "Successful admissions only, initial and post-preemption separately; DRAM counts are scheduled loads, not hypothetical lookup hits.",
            "no_progress": "Neither computed-token high-water mark nor output count advances; full-batch windows count once, per-call windows overlap.",
            "transfer_time": "Native worker completed-transfer timings; overlap with computation/other transfers, not exclusive wall overhead.",
            "instrumentation_cpu_ms": "Measured counter updates and snapshot writes; excludes original scheduling/policy work and tiny dispatch/time-reading overhead.",
            "occupancy": "Resident includes evictable idle data; peak is sampled every 5s and at idle/finish.",
        },
    }
    (directory / "telemetry-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if calls:
        keys = sorted(set().union(*(r.keys() for r in calls)))
        with (directory / "call-costs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(calls)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize_telemetry(parser.parse_args().directory), indent=2))
