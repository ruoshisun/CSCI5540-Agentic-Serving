#!/usr/bin/env python3
"""Compute request- and session-level metrics from TraceLab session_runner JSONL logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from replay_common import context_bin, depth_bin, summary_stats


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(row)
    return records


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def calculate_request_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in records:
        post = finite_number(row.get("post_timestamp"))
        complete = finite_number(row.get("complete_timestamp"))
        ttft_ms = finite_number(row.get("first_token_ms"))
        total_duration_ms = finite_number(row.get("total_duration_ms"))
        actual_output = int(row.get("output_len_actual") or 0)
        server_duration_ms = None
        if post is not None and complete is not None and complete >= post:
            server_duration_ms = (complete - post) * 1000.0
        tpot_ms = None
        if (
            server_duration_ms is not None
            and ttft_ms is not None
            and actual_output > 1
            and server_duration_ms >= ttft_ms
        ):
            tpot_ms = (server_duration_ms - ttft_ms) / (actual_output - 1)
        output.append(
            {
                "session_id": str(row.get("session_id", "")),
                "round_idx": int(row.get("round_idx") or 0),
                "request_id": str(row.get("request_id", "")),
                "status": str(row.get("status", "")),
                "arrival_time_ms": finite_number(row.get("arrival_time_ms")) or 0.0,
                "prompt_len": int(row.get("prompt_len") or 0),
                "prefix_len": int(row.get("prefix_len") or 0),
                "input_len": int(row.get("input_len") or 0),
                "output_len_target": int(row.get("output_len_target") or 0),
                "output_len_actual": actual_output,
                "submit_timestamp": finite_number(row.get("submit_timestamp")),
                "post_timestamp": post,
                "complete_timestamp": complete,
                "total_duration_ms": total_duration_ms,
                "server_duration_ms": server_duration_ms,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "tool_wait_after_ms": finite_number(row.get("tool_wait_after_ms")) or 0.0,
                "server_prefix_hit_rate": finite_number(row.get("server_prefix_hit_rate")),
                "error": row.get("error"),
            }
        )
    return output


def load_manifest(path: Path | None) -> tuple[dict[str, int], int | None]:
    if path is None:
        return {}, None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        str(item["session_id"]): int(item["depth"])
        for item in manifest.get("sessions", [])
        if "session_id" in item and "depth" in item
    }
    max_model_len = manifest.get("parameters", {}).get("max_model_len")
    return expected, int(max_model_len) if max_model_len is not None else None


def calculate_session_metrics(
    requests: list[dict[str, Any]],
    expected_depths: dict[str, int],
    max_model_len: int,
) -> tuple[list[dict[str, Any]], float | None]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in requests:
        grouped[row["session_id"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda item: item["round_idx"])

    origin_candidates: list[float] = []
    for rows in grouped.values():
        first_submit = rows[0].get("submit_timestamp") if rows else None
        if first_submit is not None:
            origin_candidates.append(first_submit - rows[0]["arrival_time_ms"] / 1000.0)
    run_origin = min(origin_candidates) if origin_candidates else None

    sessions: list[dict[str, Any]] = []
    for session_id, rows in sorted(grouped.items()):
        submits = [row["submit_timestamp"] for row in rows if row["submit_timestamp"] is not None]
        completes = [row["complete_timestamp"] for row in rows if row["complete_timestamp"] is not None]
        successes = sum(row["status"] == "SUCCESS" for row in rows)
        expected_depth = expected_depths.get(session_id, len(rows))
        completed = successes == expected_depth and len(rows) == expected_depth
        first_submit = min(submits) if submits else None
        last_complete = max(completes) if completes else None
        arrival_ms = rows[0]["arrival_time_ms"] if rows else 0.0
        release_timestamp = run_origin + arrival_ms / 1000.0 if run_origin is not None else None
        jct_release_ms = None
        if release_timestamp is not None and last_complete is not None:
            jct_release_ms = max(0.0, (last_complete - release_timestamp) * 1000.0)
        active_duration_ms = None
        if first_submit is not None and last_complete is not None:
            active_duration_ms = max(0.0, (last_complete - first_submit) * 1000.0)
        max_prompt_len = max((row["prompt_len"] for row in rows), default=0)
        max_total_len = max(
            (row["prompt_len"] + row["output_len_target"] for row in rows), default=0
        )
        sessions.append(
            {
                "session_id": session_id,
                "arrival_time_ms": arrival_ms,
                "expected_depth": expected_depth,
                "observed_rounds": len(rows),
                "successful_rounds": successes,
                "completed": completed,
                "depth_bin": depth_bin(expected_depth),
                "context_bin": context_bin(max_total_len, max_model_len),
                "max_prompt_len": max_prompt_len,
                "max_total_len": max_total_len,
                "target_output_tokens": sum(row["output_len_target"] for row in rows),
                "actual_output_tokens": sum(row["output_len_actual"] for row in rows),
                "tool_wait_ms": sum(row["tool_wait_after_ms"] for row in rows),
                "request_duration_ms_sum": sum(
                    row["total_duration_ms"] or 0.0 for row in rows
                ),
                "first_submit_timestamp": first_submit,
                "last_complete_timestamp": last_complete,
                "jct_from_release_ms": jct_release_ms,
                "active_duration_ms": active_duration_ms,
                "normalized_slowdown": None,
                "inverse_slowdown": None,
            }
        )
    return sessions, run_origin


def apply_isolated_reference(
    sessions: list[dict[str, Any]], isolated_sessions: list[dict[str, Any]]
) -> None:
    reference = {
        row["session_id"]: row["active_duration_ms"]
        for row in isolated_sessions
        if row["completed"] and row["active_duration_ms"] and row["active_duration_ms"] > 0
    }
    for row in sessions:
        baseline = reference.get(row["session_id"])
        concurrent = row.get("jct_from_release_ms")
        if baseline is not None and concurrent is not None and concurrent >= 0:
            slowdown = concurrent / baseline
            row["normalized_slowdown"] = slowdown
            row["inverse_slowdown"] = 1.0 / slowdown if slowdown > 0 else None


def jain_index(values: list[float]) -> float | None:
    if not values:
        return None
    denominator = len(values) * sum(value * value for value in values)
    return (sum(values) ** 2) / denominator if denominator > 0 else None


def grouped_session_summary(sessions: list[dict[str, Any]], field: str) -> dict[str, object]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sessions:
        groups[str(row[field])].append(row)
    return {
        key: {
            "sessions": len(rows),
            "completed_sessions": sum(bool(row["completed"]) for row in rows),
            "jct_from_release_ms": summary_stats(
                row["jct_from_release_ms"]
                for row in rows
                if row["completed"] and row["jct_from_release_ms"] is not None
            ),
            "normalized_slowdown": summary_stats(
                row["normalized_slowdown"]
                for row in rows
                if row["normalized_slowdown"] is not None
            ),
        }
        for key, rows in sorted(groups.items())
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze(
    log_path: Path,
    manifest_path: Path | None,
    isolated_log_path: Path | None,
    max_model_len_override: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    expected_depths, manifest_max_len = load_manifest(manifest_path)
    max_model_len = max_model_len_override or manifest_max_len
    if max_model_len is None or max_model_len <= 0:
        raise ValueError("max model length must come from --max-model-len or the workload manifest")

    requests = calculate_request_metrics(load_jsonl(log_path))
    sessions, run_origin = calculate_session_metrics(requests, expected_depths, max_model_len)

    if isolated_log_path is not None:
        isolated_requests = calculate_request_metrics(load_jsonl(isolated_log_path))
        isolated_sessions, _ = calculate_session_metrics(
            isolated_requests, expected_depths, max_model_len
        )
        apply_isolated_reference(sessions, isolated_sessions)

    successful_requests = [row for row in requests if row["status"] == "SUCCESS"]
    completed_sessions = [row for row in sessions if row["completed"]]
    complete_timestamps = [
        row["complete_timestamp"]
        for row in successful_requests
        if row["complete_timestamp"] is not None
    ]
    run_end = max(complete_timestamps) if complete_timestamps else None
    run_duration_s = run_end - run_origin if run_origin is not None and run_end is not None else None
    inverse_slowdowns = [
        float(row["inverse_slowdown"])
        for row in sessions
        if row["inverse_slowdown"] is not None
    ]
    actual_output_tokens = sum(row["output_len_actual"] for row in successful_requests)

    summary: dict[str, Any] = {
        "input_log": str(log_path),
        "manifest": str(manifest_path) if manifest_path else None,
        "isolated_reference_log": str(isolated_log_path) if isolated_log_path else None,
        "max_model_len": max_model_len,
        "run_origin_timestamp": run_origin,
        "run_duration_seconds": run_duration_s,
        "requests": {
            "observed": len(requests),
            "successful": len(successful_requests),
            "failed": len(requests) - len(successful_requests),
            "ttft_ms": summary_stats(
                row["ttft_ms"] for row in successful_requests if row["ttft_ms"] is not None
            ),
            "tpot_ms": summary_stats(
                row["tpot_ms"] for row in successful_requests if row["tpot_ms"] is not None
            ),
            "total_duration_ms": summary_stats(
                row["total_duration_ms"]
                for row in successful_requests
                if row["total_duration_ms"] is not None
            ),
        },
        "sessions": {
            "observed": len(sessions),
            "completed": len(completed_sessions),
            "incomplete": len(sessions) - len(completed_sessions),
            "jct_from_release_ms": summary_stats(
                row["jct_from_release_ms"]
                for row in completed_sessions
                if row["jct_from_release_ms"] is not None
            ),
            "active_duration_ms": summary_stats(
                row["active_duration_ms"]
                for row in completed_sessions
                if row["active_duration_ms"] is not None
            ),
            "normalized_slowdown": summary_stats(
                row["normalized_slowdown"]
                for row in completed_sessions
                if row["normalized_slowdown"] is not None
            ),
            "jain_fairness_inverse_slowdown": jain_index(inverse_slowdowns),
        },
        "throughput": {
            "requests_per_second": (
                len(successful_requests) / run_duration_s if run_duration_s and run_duration_s > 0 else None
            ),
            "sessions_per_second": (
                len(completed_sessions) / run_duration_s if run_duration_s and run_duration_s > 0 else None
            ),
            "output_tokens_per_second": (
                actual_output_tokens / run_duration_s if run_duration_s and run_duration_s > 0 else None
            ),
        },
        "by_depth": grouped_session_summary(sessions, "depth_bin"),
        "by_context": grouped_session_summary(sessions, "context_bin"),
    }
    return summary, sessions, requests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--isolated-log", type=Path)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--sessions-csv", required=True, type=Path)
    parser.add_argument("--requests-csv", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary, sessions, requests = analyze(
        args.log.expanduser().resolve(),
        args.manifest.expanduser().resolve() if args.manifest else None,
        args.isolated_log.expanduser().resolve() if args.isolated_log else None,
        args.max_model_len,
    )
    summary_path = args.summary.expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(args.sessions_csv.expanduser().resolve(), sessions)
    write_csv(args.requests_csv.expanduser().resolve(), requests)
    print(
        f"wrote {summary_path} | requests={summary['requests']['observed']} "
        f"sessions={summary['sessions']['observed']} completed={summary['sessions']['completed']}"
    )


if __name__ == "__main__":
    main()
