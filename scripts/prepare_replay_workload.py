#!/usr/bin/env python3
"""Create a deterministic, GPU-ready TraceLab workload and provenance manifest."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from replay_common import (
    ReplaySession,
    context_bin,
    depth_bin,
    load_replay_csv,
    portable_path,
    sha256_file,
)


def parse_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--input must use LABEL=PATH, for example claude=trace.csv")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    path = Path(raw_path).expanduser().resolve()
    if not label:
        raise argparse.ArgumentTypeError("input label cannot be empty")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"input file does not exist: {path}")
    return label, path


def validate_source_session(session: ReplaySession) -> None:
    indices = [row.round_idx for row in session.rounds]
    expected = list(range(len(indices)))
    if indices != expected:
        raise ValueError(
            f"{session.source}:{session.source_session_id}: round_idx must be contiguous from 0; "
            f"got {indices[:10]}{'...' if len(indices) > 10 else ''}"
        )
    if session.rounds and session.rounds[-1].tool_wait_after_ms != 0:
        raise ValueError(
            f"{session.source}:{session.source_session_id}: final round tool_wait_after_ms must be 0"
        )


def select_balanced(
    candidates: list[ReplaySession],
    count: int,
    max_model_len: int,
    seed: int,
) -> tuple[list[ReplaySession], Counter[str]]:
    """Round-robin across provider/depth/context strata after seeded shuffling."""
    strata: dict[tuple[str, str, str], list[ReplaySession]] = defaultdict(list)
    for session in candidates:
        key = (
            session.source,
            depth_bin(session.depth),
            context_bin(session.max_total_len, max_model_len),
        )
        strata[key].append(session)

    rng = random.Random(seed)
    keys = sorted(strata)
    for key in keys:
        rng.shuffle(strata[key])
    rng.shuffle(keys)

    chosen: list[ReplaySession] = []
    positions = {key: 0 for key in keys}
    while len(chosen) < count:
        progressed = False
        for key in keys:
            position = positions[key]
            bucket = strata[key]
            if position >= len(bucket):
                continue
            chosen.append(bucket[position])
            positions[key] += 1
            progressed = True
            if len(chosen) == count:
                break
        if not progressed:
            break

    selected_counts = Counter(
        "/".join(
            (
                session.source,
                depth_bin(session.depth),
                context_bin(session.max_total_len, max_model_len),
            )
        )
        for session in chosen
    )
    return chosen, selected_counts


def assign_arrivals(
    sessions: list[ReplaySession], pattern: str, rate: float, seed: int
) -> list[tuple[ReplaySession, float]]:
    rng = random.Random(seed + 1)
    ordered = list(sessions)
    rng.shuffle(ordered)
    arrival_ms = 0.0
    assigned: list[tuple[ReplaySession, float]] = []
    for index, session in enumerate(ordered):
        if index > 0:
            if pattern == "constant":
                arrival_ms += 1000.0 / rate
            elif pattern == "poisson":
                arrival_ms += rng.expovariate(rate) * 1000.0
            else:
                raise ValueError(f"unsupported arrival pattern: {pattern}")
        assigned.append((session, arrival_ms))
    return assigned


def write_workload(
    output_path: Path,
    assigned: list[tuple[ReplaySession, float]],
) -> list[dict[str, object]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected_manifest: list[dict[str, object]] = []
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "session_id",
            "arrival_time",
            "round_idx",
            "prefix_len",
            "input_len",
            "output_len",
            "tool_wait_after_ms",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for ordinal, (session, arrival_ms) in enumerate(assigned):
            output_id = f"s{ordinal:05d}"
            compactions = 0
            previous_full_context: int | None = None
            for row in session.rounds:
                if previous_full_context is not None and row.prefix_len < previous_full_context:
                    compactions += 1
                previous_full_context = row.prefix_len + row.input_len + row.output_len
                writer.writerow(
                    {
                        "session_id": output_id,
                        "arrival_time": f"{arrival_ms:.6f}",
                        "round_idx": row.round_idx,
                        "prefix_len": row.prefix_len,
                        "input_len": row.input_len,
                        "output_len": row.output_len,
                        "tool_wait_after_ms": f"{row.tool_wait_after_ms:.6f}",
                    }
                )
            selected_manifest.append(
                {
                    "session_id": output_id,
                    "source": session.source,
                    "source_session_id": session.source_session_id,
                    "arrival_time_ms": arrival_ms,
                    "depth": session.depth,
                    "max_prompt_len": session.max_prompt_len,
                    "max_total_len": session.max_total_len,
                    "total_output_len": session.total_output_len,
                    "total_tool_wait_ms": session.total_tool_wait_ms,
                    "compaction_events": compactions,
                }
            )
    return selected_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        type=parse_input,
        metavar="LABEL=PATH",
        help="source replay CSV; repeat to stratify across providers",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--max-model-len", required=True, type=int)
    parser.add_argument("--num-sessions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arrival-pattern", choices=("poisson", "constant"), default="poisson")
    parser.add_argument("--arrival-rate", type=float, default=1.0, help="sessions per second")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_model_len <= 0:
        raise SystemExit("--max-model-len must be positive")
    if args.num_sessions <= 0:
        raise SystemExit("--num-sessions must be positive")
    if args.arrival_rate <= 0:
        raise SystemExit("--arrival-rate must be positive")

    all_sessions: list[ReplaySession] = []
    input_manifest: list[dict[str, object]] = []
    for label, path in args.input:
        sessions = load_replay_csv(path, label)
        for session in sessions:
            validate_source_session(session)
        all_sessions.extend(sessions)
        input_manifest.append(
            {
                "label": label,
                "path": portable_path(path),
                "sha256": sha256_file(path),
                "sessions": len(sessions),
                "rounds": sum(session.depth for session in sessions),
            }
        )

    feasible = [session for session in all_sessions if session.max_total_len <= args.max_model_len]
    if len(feasible) < args.num_sessions:
        raise SystemExit(
            f"requested {args.num_sessions} sessions, but only {len(feasible)} satisfy "
            f"prompt + output <= {args.max_model_len}"
        )

    selected, selected_strata = select_balanced(
        feasible, args.num_sessions, args.max_model_len, args.seed
    )
    assigned = assign_arrivals(selected, args.arrival_pattern, args.arrival_rate, args.seed)
    output_path = args.output.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    selected_manifest = write_workload(output_path, assigned)

    source_counts = Counter(item["source"] for item in selected_manifest)
    manifest = {
        "schema": "tracelab-gpu-workload-v1",
        "parameters": {
            "max_model_len": args.max_model_len,
            "num_sessions": args.num_sessions,
            "seed": args.seed,
            "sampling": "balanced_provider_depth_context_round_robin",
            "arrival_pattern": args.arrival_pattern,
            "arrival_rate_sessions_per_second": args.arrival_rate,
        },
        "inputs": input_manifest,
        "candidate_summary": {
            "total_sessions": len(all_sessions),
            "feasible_sessions": len(feasible),
            "excluded_context_overflow_sessions": len(all_sessions) - len(feasible),
        },
        "output": {
            "path": portable_path(output_path),
            "sha256": sha256_file(output_path),
            "sessions": len(selected_manifest),
            "rounds": sum(int(item["depth"]) for item in selected_manifest),
            "source_counts": dict(sorted(source_counts.items())),
            "stratum_counts": dict(sorted(selected_strata.items())),
            "max_arrival_time_ms": max(
                (float(item["arrival_time_ms"]) for item in selected_manifest), default=0.0
            ),
            "max_total_len": max(
                (int(item["max_total_len"]) for item in selected_manifest), default=0
            ),
        },
        "sessions": selected_manifest,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"wrote {output_path} | sessions={manifest['output']['sessions']} "
        f"rounds={manifest['output']['rounds']} max_total_len={manifest['output']['max_total_len']}"
    )
    print(f"wrote {manifest_path} | workload_sha256={manifest['output']['sha256']}")


if __name__ == "__main__":
    main()
