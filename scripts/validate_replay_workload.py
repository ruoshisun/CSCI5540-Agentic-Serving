#!/usr/bin/env python3
"""Validate a GPU-ready TraceLab replay CSV and its optional manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from replay_common import load_replay_csv, portable_path, sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--max-model-len", required=True, type=int)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report", type=Path)
    return parser


def validate(trace_path: Path, max_model_len: int, manifest_path: Path | None) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        sessions = load_replay_csv(trace_path, "workload")
    except (OSError, ValueError) as exc:
        return {
            "valid": False,
            "trace": portable_path(trace_path),
            "errors": [str(exc)],
            "warnings": [],
        }

    overflow_rounds = 0
    compaction_events = 0
    prefix_extension_events = 0
    zero_input_rounds = 0
    zero_output_rounds = 0
    total_rounds = 0
    previous_arrival = -1.0
    session_ids: set[str] = set()

    for session in sessions:
        session_id = session.source_session_id
        if session_id in session_ids:
            errors.append(f"duplicate session id: {session_id}")
        session_ids.add(session_id)
        indices = [row.round_idx for row in session.rounds]
        expected = list(range(len(indices)))
        if indices != expected:
            errors.append(f"{session_id}: round_idx is not contiguous from 0")
        arrivals = {row.arrival_time_ms for row in session.rounds}
        if len(arrivals) != 1:
            errors.append(f"{session_id}: rounds have inconsistent arrival_time values")
        arrival = session.rounds[0].arrival_time_ms if session.rounds else 0.0
        if arrival < previous_arrival:
            errors.append("sessions are not ordered by nondecreasing arrival_time")
        previous_arrival = arrival
        if session.rounds and session.rounds[-1].tool_wait_after_ms != 0:
            errors.append(f"{session_id}: final round tool_wait_after_ms must be 0")

        previous_full_context: int | None = None
        for row in session.rounds:
            total_rounds += 1
            if row.input_len == 0:
                zero_input_rounds += 1
            if row.output_len == 0:
                zero_output_rounds += 1
            if row.total_len > max_model_len:
                overflow_rounds += 1
                if overflow_rounds <= 10:
                    errors.append(
                        f"{session_id} round {row.round_idx}: prompt + output "
                        f"{row.total_len} exceeds {max_model_len}"
                    )
            if previous_full_context is not None:
                if row.prefix_len < previous_full_context:
                    compaction_events += 1
                elif row.prefix_len > previous_full_context:
                    prefix_extension_events += 1
            previous_full_context = row.prefix_len + row.input_len + row.output_len

    if overflow_rounds > 10:
        errors.append(f"{overflow_rounds - 10} additional context-overflow rounds omitted")
    if zero_input_rounds:
        warnings.append(f"{zero_input_rounds} rounds have zero input_len")
    if zero_output_rounds:
        warnings.append(f"{zero_output_rounds} rounds have zero output_len")
    if prefix_extension_events:
        warnings.append(
            f"{prefix_extension_events} transitions have prefix_len larger than the prior "
            "visible full context; the runner will synthesize the missing prefix tokens"
        )

    manifest_checks: dict[str, object] | None = None
    if manifest_path is not None:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            output = manifest.get("output", {})
            parameters = manifest.get("parameters", {})
            expected_hash = output.get("sha256")
            actual_hash = sha256_file(trace_path)
            manifest_checks = {
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "sha256_matches": expected_hash == actual_hash,
                "session_count_matches": output.get("sessions") == len(sessions),
                "round_count_matches": output.get("rounds") == total_rounds,
                "max_model_len_matches": parameters.get("max_model_len") == max_model_len,
            }
            for name, matched in manifest_checks.items():
                if name.endswith("_matches") and not matched:
                    errors.append(f"manifest check failed: {name}")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"failed to read manifest: {exc}")

    return {
        "valid": not errors,
        "trace": portable_path(trace_path),
        "trace_sha256": sha256_file(trace_path),
        "max_model_len": max_model_len,
        "sessions": len(sessions),
        "rounds": total_rounds,
        "max_prompt_len": max((session.max_prompt_len for session in sessions), default=0),
        "max_total_len": max((session.max_total_len for session in sessions), default=0),
        "overflow_rounds": overflow_rounds,
        "compaction_events": compaction_events,
        "prefix_extension_events": prefix_extension_events,
        "manifest_checks": manifest_checks,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.max_model_len <= 0:
        raise SystemExit("--max-model-len must be positive")
    trace_path = args.trace.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve() if args.manifest else None
    report = validate(trace_path, args.max_model_len, manifest_path)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {report_path}")
    print(rendered)
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
