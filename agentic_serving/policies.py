"""Policy state independent of vLLM, using milliseconds of active engine time."""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass
from pathlib import Path


POLICIES = {"fcfs", "mlfq", "plas", "request_srpt", "session_srpt"}


@dataclass(frozen=True)
class PolicyConfig:
    base_quantum_ms: float = 10.0
    num_levels: int = 10
    starvation_ms: float = 1000.0
    prefill_ms_per_token: float = 0.01
    profile_path: str | None = None
    event_log: str | None = None

    def __post_init__(self):
        for name in ("base_quantum_ms", "starvation_ms", "prefill_ms_per_token"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.num_levels) is not int or not 1 <= self.num_levels <= 32:
            raise ValueError("num_levels must be an integer in [1, 32]")

    @classmethod
    def load(cls, path: str | None) -> PolicyConfig:
        return cls(**json.loads(Path(path).read_text())) if path else cls()

    def quantum(self, level: int) -> float:
        return self.base_quantum_ms * 2**level


@dataclass(frozen=True)
class ServiceSegment:
    prompt_start: int
    prompt_end: int
    output_start: int
    output_end: int
    elapsed_ms: float

    def remaining(self, prompt_done: int, output_done: int) -> float:
        if self.prompt_end > self.prompt_start:
            fraction = (prompt_done - self.prompt_start) / (
                self.prompt_end - self.prompt_start
            )
        else:
            fraction = (output_done - self.output_start) / (
                self.output_end - self.output_start
            )
        return self.elapsed_ms * (1 - min(1.0, max(0.0, fraction)))


class ServiceProfiles:
    """Fixed isolated profiles; progress, rather than batch wall time, consumes them."""

    def __init__(self, data: dict):
        if data.get("schema") != "agentic-service-profile-v1":
            raise ValueError("Unsupported service profile schema")
        if data.get("service_clock") != "engine_step_wall_ms":
            raise ValueError("Profile uses a different service clock")
        self.workload_sha256 = data["workload_sha256"]
        self.engine_signature = data["engine_signature"]
        self.rounds: dict[tuple[str, int], dict] = {}
        self.suffix: dict[tuple[str, int], float] = {}
        sessions: dict[str, list[dict]] = {}
        for row in data["rounds"]:
            sid, idx = row["session_id"], row["round_idx"]
            key = (sid, idx)
            if key in self.rounds:
                raise ValueError(f"Duplicate profile round {key}")
            segments = [ServiceSegment(**s) for s in row["segments"]]
            if not segments:
                raise ValueError(f"Empty profile round {key}")
            for seg in segments:
                if not math.isfinite(seg.elapsed_ms) or seg.elapsed_ms <= 0:
                    raise ValueError(f"Invalid profile service for {key}")
                if min(seg.prompt_start, seg.output_start) < 0 or (
                    seg.prompt_end < seg.prompt_start
                    or seg.output_end < seg.output_start
                    or (seg.prompt_end == seg.prompt_start
                        and seg.output_end == seg.output_start)
                ):
                    raise ValueError(f"Invalid profile progress for {key}")
            self.rounds[key] = {**row, "segments": segments}
            sessions.setdefault(sid, []).append(row)
        if not sessions:
            raise ValueError("No profiles")
        for sid, rounds in sessions.items():
            rounds.sort(key=lambda r: r["round_idx"])
            if [r["round_idx"] for r in rounds] != list(range(len(rounds))):
                raise ValueError(f"Non-contiguous profile rounds for {sid}")
            future = 0.0
            for row in reversed(rounds):
                key = (sid, row["round_idx"])
                self.suffix[key] = future
                future += sum(s.elapsed_ms for s in self.rounds[key]["segments"])

    @classmethod
    def load(cls, path: str) -> ServiceProfiles:
        return cls(json.loads(Path(path).read_text()))

    def remaining(self, state: CallState, whole_session: bool) -> float:
        key = (state.session_id, state.round_idx)
        current = sum(
            s.remaining(state.prompt_done, state.output_done)
            for s in self.rounds[key]["segments"]
        )
        return current + (self.suffix[key] if whole_session else 0.0)


@dataclass
class CallState:
    request_id: str
    session_id: str
    round_idx: int
    prompt_len: int
    arrival: float
    ticket: int
    level: int = 0
    level_service_ms: float = 0.0
    service_ms: float = 0.0
    prompt_done: int = 0
    output_done: int = 0
    waiting_since: float = 0.0


class PolicyState:
    def __init__(self, policy: str, config: PolicyConfig,
                 profiles: ServiceProfiles | None = None):
        if policy not in POLICIES:
            raise ValueError(f"Unknown scheduling policy {policy}")
        if policy.endswith("srpt") and profiles is None:
            raise ValueError("SRPT requires complete isolated service profiles")
        self.policy, self.config, self.profiles = policy, config, profiles
        self.calls: dict[str, CallState] = {}
        self.session_service: dict[str, float] = {}
        self.active_sessions: dict[str, str] = {}
        self.next_round: dict[str, int] = {}
        self._ticket = 0

    def ticket(self) -> int:
        self._ticket += 1
        return self._ticket

    def add(self, request_id: str, session_id: str, round_idx: int,
            prompt_len: int, output_len: int, arrival: float, now: float,
            workload_sha256: str) -> CallState:
        if request_id in self.calls:
            raise ValueError(f"Duplicate request ID {request_id}")
        if session_id in self.active_sessions:
            raise ValueError(f"Concurrent calls in linear session {session_id}")
        if round_idx != self.next_round.get(session_id, 0):
            raise ValueError(f"Out-of-order round {session_id}:{round_idx}")
        if self.profiles is not None:
            if workload_sha256 != self.profiles.workload_sha256:
                raise ValueError("Workload SHA-256 differs from isolated profiles")
            row = self.profiles.rounds.get((session_id, round_idx))
            if row is None or (row["prompt_len"], row["output_len"]) != (
                prompt_len, output_len
            ):
                raise ValueError(f"Missing/mismatched profile {session_id}:{round_idx}")
        state = CallState(request_id, session_id, round_idx, prompt_len,
                          arrival, self.ticket(), waiting_since=now)
        cfg = self.config
        if self.policy == "mlfq":
            predicted_ms = prompt_len * cfg.prefill_ms_per_token
            state.level = min(cfg.num_levels - 1, max(0, math.ceil(
                math.log2(max(predicted_ms / cfg.base_quantum_ms, 1.0))
            )))
        elif self.policy == "plas":
            service = self.session_service.get(session_id, 0.0)
            thresholds = [cfg.base_quantum_ms * (2**i - 1)
                          for i in range(1, cfg.num_levels)]
            state.level = bisect.bisect_right(thresholds, service)
        self.calls[request_id] = state
        self.active_sessions[session_id] = request_id
        return state

    def age(self, now: float) -> None:
        if self.policy not in {"mlfq", "plas"}:
            return
        for state in self.calls.values():
            if (now - state.waiting_since) * 1000 >= self.config.starvation_ms:
                state.level = 0
                state.level_service_ms = 0.0
                state.ticket = self.ticket()
                state.waiting_since = now

    def key(self, request_id: str) -> tuple:
        state = self.calls[request_id]
        if self.policy == "fcfs":
            return state.arrival, state.ticket, request_id
        if self.policy in {"mlfq", "plas"}:
            return state.level, state.ticket, state.arrival, request_id
        assert self.profiles is not None
        return (self.profiles.remaining(state, self.policy == "session_srpt"),
                state.arrival, state.ticket, request_id)

    def charge(self, request_id: str, elapsed_ms: float, prompt_done: int,
               output_done: int, now: float) -> None:
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("Invalid service duration")
        state = self.calls[request_id]
        state.service_ms += elapsed_ms
        state.prompt_done = max(state.prompt_done, prompt_done)
        state.output_done = max(state.output_done, output_done)
        state.waiting_since = now
        if self.policy in {"mlfq", "plas"}:
            state.level_service_ms += elapsed_ms
            while state.level_service_ms >= self.config.quantum(state.level):
                state.level_service_ms -= self.config.quantum(state.level)
                state.level = min(state.level + 1, self.config.num_levels - 1)
                state.ticket = self.ticket()

    def finish(self, request_id: str) -> CallState:
        state = self.calls.pop(request_id)
        sid = state.session_id
        self.session_service[sid] = (
            self.session_service.get(sid, 0.0) + state.service_ms
        )
        self.active_sessions.pop(sid)
        self.next_round[sid] = state.round_idx + 1
        return state
