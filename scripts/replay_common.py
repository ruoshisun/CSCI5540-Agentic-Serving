"""Shared helpers for preparing, validating, and analyzing TraceLab replays."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


def portable_path(path: Path) -> str:
    """Prefer a working-tree-relative path in artifacts intended for sharing."""
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


@dataclass(frozen=True)
class ReplayRound:
    session_id: str
    round_idx: int
    input_len: int
    output_len: int
    prefix_len: int
    tool_wait_after_ms: float
    arrival_time_ms: float = 0.0

    @property
    def prompt_len(self) -> int:
        return self.prefix_len + self.input_len

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.output_len


@dataclass
class ReplaySession:
    source: str
    source_session_id: str
    rounds: list[ReplayRound]

    @property
    def depth(self) -> int:
        return len(self.rounds)

    @property
    def max_prompt_len(self) -> int:
        return max((row.prompt_len for row in self.rounds), default=0)

    @property
    def max_total_len(self) -> int:
        return max((row.total_len for row in self.rounds), default=0)

    @property
    def total_output_len(self) -> int:
        return sum(row.output_len for row in self.rounds)

    @property
    def total_tool_wait_ms(self) -> float:
        return sum(row.tool_wait_after_ms for row in self.rounds)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_nonnegative_int(value: str | None, field: str, line: int) -> int:
    try:
        number = int(value or "")
    except ValueError as exc:
        raise ValueError(f"line {line}: invalid {field}: {value!r}") from exc
    if number < 0:
        raise ValueError(f"line {line}: {field} must be nonnegative: {number}")
    return number


def parse_nonnegative_float(value: str | None, field: str, line: int) -> float:
    try:
        number = float(value or "")
    except ValueError as exc:
        raise ValueError(f"line {line}: invalid {field}: {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"line {line}: {field} must be finite and nonnegative: {number}")
    return number


def load_replay_csv(path: Path, source: str) -> list[ReplaySession]:
    """Load one canonical TraceLab replay CSV and preserve first-seen session order."""
    sessions: dict[str, list[ReplayRound]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or [])
        session_field = "session_id" if "session_id" in headers else "id" if "id" in headers else None
        required = {"round_idx", "input_len", "output_len", "prefix_len", "tool_wait_after_ms"}
        missing = sorted(required - headers)
        if session_field is None:
            missing.insert(0, "session_id/id")
        if missing:
            raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")

        for line, row in enumerate(reader, start=2):
            session_id = (row.get(session_field) or "").strip()
            if not session_id:
                raise ValueError(f"line {line}: empty session id")
            replay_round = ReplayRound(
                session_id=session_id,
                round_idx=parse_nonnegative_int(row.get("round_idx"), "round_idx", line),
                input_len=parse_nonnegative_int(row.get("input_len"), "input_len", line),
                output_len=parse_nonnegative_int(row.get("output_len"), "output_len", line),
                prefix_len=parse_nonnegative_int(row.get("prefix_len"), "prefix_len", line),
                tool_wait_after_ms=parse_nonnegative_float(
                    row.get("tool_wait_after_ms"), "tool_wait_after_ms", line
                ),
                arrival_time_ms=parse_nonnegative_float(
                    row.get("arrival_time", "0") or "0", "arrival_time", line
                ),
            )
            sessions.setdefault(session_id, []).append(replay_round)

    result: list[ReplaySession] = []
    for session_id, rounds in sessions.items():
        rounds.sort(key=lambda item: item.round_idx)
        result.append(ReplaySession(source=source, source_session_id=session_id, rounds=rounds))
    return result


def depth_bin(depth: int) -> str:
    if depth <= 4:
        return "short_1_4"
    if depth <= 16:
        return "medium_5_16"
    return "long_17_plus"


def context_bin(max_total_len: int, max_model_len: int) -> str:
    ratio = max_total_len / max_model_len if max_model_len else 1.0
    if ratio <= 0.25:
        return "ctx_0_25"
    if ratio <= 0.50:
        return "ctx_25_50"
    if ratio <= 0.75:
        return "ctx_50_75"
    return "ctx_75_100"


def percentile(values: Iterable[float], quantile: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return float(ordered[0])
    position = min(max(quantile, 0.0), 1.0) * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def summary_stats(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = list(values)
    if not materialized:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": len(materialized),
        "mean": sum(materialized) / len(materialized),
        "p50": percentile(materialized, 0.50),
        "p95": percentile(materialized, 0.95),
        "max": max(materialized),
    }
