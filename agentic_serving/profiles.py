"""Build complete oracle profiles from an isolated, instrumented FCFS replay."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_serving.policies import ServiceProfiles


def build_profiles(event_log: Path, manifest_path: Path, run_id: str) -> dict:
    manifest = json.loads(manifest_path.read_text())
    expected = {(s["session_id"], i) for s in manifest["sessions"]
                for i in range(s["depth"])}
    digest = manifest["output"]["sha256"]
    current_engine = None
    signature = None
    calls: dict[str, dict] = {}
    finished: set[str] = set()
    for line in event_log.read_text().splitlines():
        event = json.loads(line)
        kind = event["event"]
        if kind == "engine":
            current_engine = event
        elif kind == "arrive" and event["metadata"]["as_run_id"] == run_id:
            if current_engine is None or current_engine["policy"] != "fcfs":
                raise ValueError("Profiles must come from instrumented FCFS")
            meta = event["metadata"]
            if meta.get("as_isolated") != 1:
                raise ValueError("Run is not marked as isolated")
            if meta["as_workload_sha256"] != digest:
                raise ValueError("Profile run and manifest SHA-256 differ")
            sig = current_engine["engine_signature"]
            if signature is not None and signature != sig:
                raise ValueError("Mixed engine configurations in profile run")
            signature = sig
            rid = event["request_id"]
            if rid in calls:
                raise ValueError(f"Duplicate profile request {rid}")
            calls[rid] = {k: event[k] for k in (
                "session_id", "round_idx", "prompt_len", "output_len"
            )}
            calls[rid]["segments"] = []
        elif kind == "step":
            matching = [r for r in event["calls"] if r["request_id"] in calls]
            if matching and len(event["calls"]) != 1:
                raise ValueError("Isolated profile step contains multiple calls")
            for record in matching:
                if record["num_preemptions"]:
                    raise ValueError("Isolated profile contains recomputation")
                segment = {k: record[k] for k in (
                    "prompt_start", "prompt_end", "output_start", "output_end",
                    "elapsed_ms"
                )}
                calls[record["request_id"]]["segments"].append(segment)
        elif kind == "finish" and event["request_id"] in calls:
            rid = event["request_id"]
            if event["status"] not in {"FINISHED_LENGTH_CAPPED", "FINISHED_STOPPED"}:
                raise ValueError(f"Unsuccessful isolated call {rid}")
            if event["output_len"] != calls[rid]["output_len"]:
                raise ValueError(f"Output length mismatch for {rid}")
            if rid in finished:
                raise ValueError(f"Duplicate completion {rid}")
            finished.add(rid)
    actual = {(r["session_id"], r["round_idx"]) for r in calls.values()}
    if actual != expected or len(calls) != len(expected) or finished != set(calls):
        raise ValueError("Isolated profile must cover every manifest round exactly once")
    result = {
        "schema": "agentic-service-profile-v1",
        "service_clock": "engine_step_wall_ms",
        "workload_sha256": digest, "engine_signature": signature,
        "run_id": run_id,
        "rounds": sorted(calls.values(), key=lambda r: (
            r["session_id"], r["round_idx"]
        )),
    }
    ServiceProfiles(result)
    return result
