#!/usr/bin/env python3
"""Self-contained GPU0 experiment supervisor; survives loss of the Codex session."""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from agentic_serving.profiles import build_profiles
from analyze_replay_results import (
    analyze, apply_isolated_reference, grouped_session_summary, jain_index, write_csv,
)
from replay_common import sha256_file, summary_stats
from validate_replay_workload import validate


POLICIES = ("fcfs", "mlfq", "plas", "request_srpt", "session_srpt")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def prepare_smoke(trace: Path, manifest: Path, directory: Path) -> tuple[Path, Path]:
    """Select the smallest complete one-round session from the real workload."""
    source = json.loads(manifest.read_text())
    selected = min((s for s in source["sessions"] if s["depth"] == 1),
                   key=lambda s: s["max_prompt_len"] + s["total_output_len"])
    with trace.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [r for r in reader if r["session_id"] == selected["session_id"]]
    if len(rows) != 1:
        raise ValueError("Smoke selection is not a complete single-round session")
    rows[0]["arrival_time"] = "0.000000"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "smoke.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    item = {**selected, "arrival_time_ms": 0.0}
    result = {
        "schema": "tracelab-gpu-workload-v1",
        "parameters": {"max_model_len": source["parameters"]["max_model_len"],
                       "selection": "smallest_complete_single_round_session"},
        "output": {"sha256": sha256_file(target), "sessions": 1, "rounds": 1},
        "sessions": [item], "parent_workload_sha256": source["output"]["sha256"],
    }
    mf = directory / "smoke.manifest.json"
    atomic_json(mf, result)
    report = validate(target, result["parameters"]["max_model_len"], mf)
    if not report["valid"]:
        raise ValueError(report["errors"])
    atomic_json(directory / "smoke.validation.json", report)
    return target, mf


def write_validation_workload(directory, name, rows, max_model_len=131072):
    """Keep regression workloads separate from the original 32-session trace."""
    directory.mkdir(parents=True, exist_ok=True)
    trace, manifest = directory / f"{name}.csv", directory / f"{name}.manifest.json"
    with trace.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from replay_common import load_replay_csv
    sessions = load_replay_csv(trace, "validation")
    atomic_json(manifest, {
        "schema": "tracelab-gpu-workload-v1",
        "parameters": {"max_model_len": max_model_len, "selection": name},
        "output": {"sha256": sha256_file(trace), "sessions": len(sessions),
                   "rounds": len(rows)},
        "sessions": [{"session_id": s.source_session_id, "depth": s.depth,
                      "total_tool_wait_ms": s.total_tool_wait_ms}
                     for s in sessions],
    })
    result = validate(trace, max_model_len, manifest)
    if not result["valid"]:
        raise ValueError(result["errors"])
    return trace, manifest


def prepare_regressions(trace, directory):
    with trace.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["session_id"] == "s00017" and int(r["round_idx"]) <= 20]
    if len(rows) != 21:
        raise ValueError("Missing original failure reproducer s00017:20")
    for row in rows:
        row["arrival_time"] = 0
    rows[-1]["tool_wait_after_ms"] = 0
    unicode_trace = write_validation_workload(directory, "unicode_original", rows)
    # Combined contexts exceed GPU KV capacity. Short tool waits allow an old
    # session's KV to be evicted and subsequently loaded from native CPU cache.
    rows = []
    for i in range(20):
        for idx, output in enumerate((24, 96, 16)):
            rows.append({"session_id": f"pressure{i:02d}", "arrival_time": i * 20,
                         "round_idx": idx,
                         "prefix_len": (0, 24576, 25600)[idx],
                         "input_len": (24576, 1024, 1024)[idx],
                         "output_len": output,
                         "tool_wait_after_ms": (12000, 2000, 0)[idx]})
    pressure = write_validation_workload(directory, "pressure", rows)
    return unicode_trace, pressure


def prepare_blocking_regression(trace, directory):
    """Keep the real mixed context sizes; shorten decode/waits for a bounded check."""
    with trace.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["round_idx"]) < 2]
    sessions = list(dict.fromkeys(r["session_id"] for r in rows))
    for sid in sessions:
        group = [r for r in rows if r["session_id"] == sid]
        for r in group:
            r["arrival_time"] = sessions.index(sid) * 20
            r["output_len"] = min(int(r["output_len"]), 64)
            r["tool_wait_after_ms"] = 250 if r is not group[-1] else 0
    return write_validation_workload(directory, "mixed_context_blocking", rows)


def reuse_unicode_validation(reference, current_hashes, settings, trace, manifest, target):
    """Reuse the long GPU reproducer only when its client and engine are unchanged."""
    prior_hashes = json.loads((reference / "source-hashes.json").read_text())
    protected = [name for name in current_hashes if name.startswith("agentic_serving/")]
    protected += ["scripts/serve_experiment.py", "scripts/replay_experiment.py",
                  "scripts/replay_common.py", "scripts/validate_replay_workload.py",
                  "configs/scheduler.json"]
    if any(prior_hashes.get(name) != current_hashes[name]
           or sha256_file(reference / "code" / name) != current_hashes[name]
           for name in protected):
        raise ValueError("Cannot reuse Unicode validation after client/engine code changed")
    prior_settings = json.loads((reference / "run-config.json").read_text())
    if any(str(prior_settings.get(k)) != v for k, v in settings.items()):
        raise ValueError("Unicode validation engine settings changed")
    if sha256_file(reference / "validation-workloads/unicode_original.csv") != sha256_file(trace):
        raise ValueError("Unicode reproducer workload changed")
    stage = reference / "validation_unicode"
    summary, _, _ = analyze(stage / "replay.jsonl", manifest, None, None)
    rows = [json.loads(line) for line in (stage / "replay.jsonl").read_text().splitlines()]
    if (summary["requests"]["successful"] != 21 or summary["requests"]["failed"]
            or summary["sessions"]["completed"] != 1
            or any(r["output_len_actual"] != r["output_len_target"] for r in rows)
            or not sum(r.get("stream_unicode_separators", 0) for r in rows)):
        raise ValueError("Unicode reference is incomplete")
    shutil.copytree(stage, target)


def stop_process(process, grace=45):
    """Stop only the process group created by this supervisor."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def cleanup_offload_files(server_log: Path) -> list[str]:
    """Remove only mmap files identified in this server's own startup log."""
    if not server_log.exists():
        return []
    paths = re.findall(r"Created mmap file (/dev/shm/vllm_offload_[0-9a-f-]+\.mmap)",
                       server_log.read_text(errors="replace"))
    removed = []
    for name in set(paths):
        path = Path(name)
        try:
            if not path.is_symlink() and path.stat().st_uid == os.geteuid():
                path.unlink()
                removed.append(name)
        except FileNotFoundError:
            pass
    return removed


def calibrate_config(profile: dict) -> dict:
    prefill_ms, prefill_tokens = 0.0, 0
    decode_steps = []
    longest_prefill_ms = 0.0
    for row in profile["rounds"]:
        round_prefill_ms = 0.0
        for segment in row["segments"]:
            count = segment["prompt_end"] - segment["prompt_start"]
            if count > 0:
                prefill_ms += segment["elapsed_ms"]
                prefill_tokens += count
                round_prefill_ms += segment["elapsed_ms"]
            else:
                decode_steps.append(segment["elapsed_ms"])
        longest_prefill_ms = max(longest_prefill_ms, round_prefill_ms)
    if not prefill_tokens or not decode_steps:
        raise ValueError("Profiling has insufficient prefill/decode measurements")
    quantum = max(10.0, statistics.median(decode_steps))
    return {"base_quantum_ms": quantum, "num_levels": 16,
            "starvation_ms": max(1000.0, quantum * 20, 2 * longest_prefill_ms),
            "prefill_ms_per_token": prefill_ms / prefill_tokens}


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "status.json").exists():
            raise ValueError("Use a fresh output directory")
        self.state = {"pid": os.getpid(), "started_at": utc_now(),
                      "state": "starting", "stage": "preflight",
                      "gpu": 0, "completed": [], "failures": []}
        self.server = None
        self.client = None
        self.code = self.output / "code"
        self.profile_path = None
        self.profile_log = None
        self.config = self.output / "scheduler.json"
        self._heartbeat = 0.0
        # Unix-domain IPC socket paths must fit sockaddr_un.sun_path (107 bytes).
        self.runtime_tmp = Path(tempfile.mkdtemp(prefix="as-night-", dir="/tmp"))
        self.env = dict(os.environ)
        self.env.update({
            "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
            "VLLM_CACHE_ROOT": str(self.output / "runtime-cache"),
            "VLLM_USE_SIMPLE_KV_OFFLOAD": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "PATH": str(Path(sys.executable).parent) + os.pathsep + self.env.get("PATH", ""),
            "PYTHONPATH": str(self.code),
            "TMPDIR": str(self.runtime_tmp),
            "TORCHINDUCTOR_CACHE_DIR": str(self.output / "runtime-cache/inductor"),
            "TRITON_CACHE_DIR": str(self.output / "runtime-cache/triton"),
        })
        self.env.pop("VLLM_TARGET_DEVICE", None)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                     "http_proxy", "https_proxy", "all_proxy"):
            self.env.pop(name, None)
        self.env["NO_PROXY"] = self.env["no_proxy"] = "127.0.0.1,localhost"
        self.save(runtime_tmp=str(self.runtime_tmp))

    def save(self, **changes):
        self.state.update(changes)
        self.state["updated_at"] = utc_now()
        atomic_json(self.output / "status.json", self.state)

    def note(self, message):
        print(f"[{utc_now()}] {message}", flush=True)

    def check_stop(self):
        if (self.output / "STOP").exists():
            raise InterruptedError("STOP file requested shutdown")

    def heartbeat(self, log=None):
        self.check_stop()
        if time.monotonic() - self._heartbeat < 15:
            return
        progress = None
        if log is not None and log.exists():
            with log.open() as stream:
                progress = sum(1 for line in stream if line.strip())
        self.save(observed_rounds=progress,
                  server_pid=self.server.pid if self.server else None,
                  replay_pid=self.client.pid if self.client else None)
        self._heartbeat = time.monotonic()

    def snapshot(self):
        self.code.mkdir()
        for folder in ("agentic_serving", "scripts", "configs", "workloads"):
            shutil.copytree(ROOT / folder, self.code / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        files = {str(p.relative_to(self.code)): sha256_file(p)
                 for p in self.code.rglob("*") if p.is_file()}
        atomic_json(self.output / "source-hashes.json", files)
        atomic_json(self.output / "run-config.json", {
            **{k: str(v) if isinstance(v, Path) else v
               for k, v in vars(self.args).items()}, "output": str(self.output),
            "model": str(self.args.model), "policies": getattr(self.args, "policies", POLICIES),
            "service_clock": "engine_step_wall_ms",
            "flashinfer_sampler": False,
            "profile_wait_scale": 0, "policy_wait_scale": self.args.wait_scale,
        })
        atomic_json(self.config, json.loads((ROOT / "configs/scheduler.json").read_text()))

    def preflight(self):
        for command, name in ((["nvidia-smi", "-i", "0", "-q"], "gpu0.txt"),
                              ([sys.executable, "-c", (
                                  "import torch,vllm; from vllm.platforms import current_platform; "
                                  "current_platform.import_kernels(); "
                                  "print('vLLM',vllm.__version__,'torch',torch.__version__); "
                                  "assert torch.cuda.is_available(); "
                                  "print(torch.cuda.get_device_name(0)); "
                                  "print(torch.ones(1,device='cuda'))"
                              )], "environment.txt")):
            with (self.output / name).open("w") as log:
                subprocess.run(command, env=self.env, stdout=log,
                               stderr=subprocess.STDOUT, timeout=120, check=True)
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", self.args.port))
        trace, mf = self.workload()
        report = validate(trace, 131072, mf)
        atomic_json(self.output / "workload.validation.json", report)
        if not report["valid"]:
            raise ValueError(report["errors"])

    def workload(self):
        base = self.code / "workloads/tracelab_128k_32s_seed0"
        return base.with_suffix(".csv"), base.with_suffix(".manifest.json")

    def start_server(self, policy, directory, profiles=None):
        command = [sys.executable, str(self.code / "scripts/serve_experiment.py"),
                   "--policy", policy, "--model", str(self.args.model),
                   "--config", str(self.config), "--events", str(directory / "events.jsonl"),
                   "--tensor-parallel-size", "1", "--max-num-seqs", str(self.args.max_seqs),
                   "--max-model-len", str(getattr(self.args, "max_model_len", 131072)),
                   "--max-num-batched-tokens", str(self.args.batch_tokens),
                   "--long-prefill-token-threshold", str(self.args.chunk_tokens),
                   "--kv-cache-gib", str(self.args.gpu_kv_gib),
                   "--cpu-kv-gib", str(self.args.cpu_kv_gib),
                   "--port", str(self.args.port)]
        command += ["--offload-mode", getattr(self.args, "offload_mode", "prompt"),
                    "--telemetry", getattr(self.args, "telemetry", "steps")]
        if self.args.enforce_eager:
            command.append("--enforce-eager")
        if profiles:
            command += ["--profiles", str(profiles)]
        atomic_json(directory / "server-command.json", command)
        log = (directory / "server.log").open("w")
        self.server = subprocess.Popen(command, env=self.env, cwd=self.code,
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        self.save(state="running", activity="starting_server", server_pid=self.server.pid,
                  observed_rounds=0)
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            self.heartbeat()
            if self.server.poll() is not None:
                raise RuntimeError(f"Server exited {self.server.returncode}; see {directory}/server.log")
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.args.port}/health", timeout=2
                ) as response:
                    if response.status == 200:
                        self.note(f"{self.state['stage']}: server ready PID {self.server.pid}")
                        return
            except (OSError, TimeoutError):
                pass
            time.sleep(2)
        raise TimeoutError("Server startup timed out")

    def run_stage(self, stage, policy, trace, manifest, isolated=False, profiles=None):
        directory = self.output / stage
        directory.mkdir()
        self.save(stage=stage, policy=policy, activity="starting_server", stage_started_at=utc_now())
        self.note(f"Starting {stage} ({policy}), fresh server and KV cache")
        try:
            self.start_server(policy, directory, profiles)
            log_path = directory / "replay.jsonl"
            command = [sys.executable, str(self.code / "scripts/replay_experiment.py"),
                       "--trace", str(trace), "--manifest", str(manifest),
                       "--tokenizer", str(self.args.model), "--run-id", stage,
                       "--base-url", f"http://127.0.0.1:{self.args.port}/v1",
                       "--wait-scale", "0" if isolated else str(self.args.wait_scale),
                       "--log", str(log_path)]
            if isolated:
                command.append("--isolated")
            atomic_json(directory / "replay-command.json", command)
            log = (directory / "client.log").open("w")
            self.client = subprocess.Popen(command, env=self.env, cwd=self.code,
                                           stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
            self.save(activity="replaying", replay_pid=self.client.pid)
            deadline = time.monotonic() + (
                self.args.profile_timeout if isolated else self.args.policy_timeout
            )
            while self.client.poll() is None:
                self.heartbeat(log_path)
                if self.server.poll() is not None:
                    raise RuntimeError("Server died during replay")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Replay timeout for {stage}")
                time.sleep(2)
            if self.client.returncode != 0:
                raise RuntimeError(f"Replay exited {self.client.returncode}; see {directory}/client.log")
            if getattr(self.args, "telemetry", "steps") == "aggregate":
                # Let the native connector report its last asynchronous store completions.
                for _ in range(3):
                    self.heartbeat(log_path)
                    time.sleep(1)
            summary, sessions, requests = analyze(log_path, manifest, None, None)
            expected = json.loads(manifest.read_text())["output"]
            if (summary["requests"]["successful"] != expected["rounds"]
                    or summary["sessions"]["completed"] != expected["sessions"]):
                raise RuntimeError("Incomplete replay; expected every session and round")
            if any(r["output_len_actual"] != r["output_len_target"]
                   or r["ttft_ms"] is None for r in requests):
                raise RuntimeError("Output lengths or first-token statistics failed validation")
            if self.profile_log is not None and not isolated:
                _, reference, _ = analyze(self.profile_log, manifest, None, None)
                waits = {s["session_id"]: s["total_tool_wait_ms"] * self.args.wait_scale
                         for s in json.loads(manifest.read_text())["sessions"]}
                reference = copy.deepcopy(reference)
                for row in reference:
                    row["active_duration_ms"] += waits[row["session_id"]]
                apply_isolated_reference(sessions, reference)
                summary["sessions"]["normalized_slowdown"] = summary_stats(
                    r["normalized_slowdown"] for r in sessions
                    if r["normalized_slowdown"] is not None
                )
                summary["sessions"]["jain_fairness_inverse_slowdown"] = jain_index([
                    r["inverse_slowdown"] for r in sessions
                    if r["inverse_slowdown"] is not None
                ])
                summary["isolated_reference_method"] = (
                    "measured no-wait isolated session duration + scaled trace tool wait"
                )
                summary["by_depth"] = grouped_session_summary(sessions, "depth_bin")
                summary["by_context"] = grouped_session_summary(sessions, "context_bin")
            atomic_json(directory / "metrics.json", summary)
            write_csv(directory / "sessions.csv", sessions)
            write_csv(directory / "requests.csv", requests)
            self.state["completed"].append(stage)
            self.save(activity="stage_complete", observed_rounds=expected["rounds"])
            self.note(f"{stage}: {expected['sessions']} sessions / {expected['rounds']} rounds passed")
            if stage in POLICIES:
                self.write_comparison()
            return directory
        finally:
            stop_process(self.client)
            stop_process(self.server)
            self.client = self.server = None
            removed = cleanup_offload_files(directory / "server.log")
            if removed:
                self.note(f"Released stage CPU KV mmap files: {removed}")
            self.save(server_pid=None, replay_pid=None)

    def failure(self, stage, exc):
        self.note(f"FAILED {stage}: {exc}")
        self.state["failures"].append({"stage": stage, "error": str(exc),
                                        "at": utc_now(), "traceback": traceback.format_exc()})
        self.save()

    def validation_settings(self):
        settings = {name: str(getattr(self.args, name)) for name in (
            "model", "gpu_kv_gib", "cpu_kv_gib", "max_seqs", "batch_tokens",
            "chunk_tokens", "enforce_eager",
        )}
        # Legacy receipts omit these fields; legacy resume remains prompt-only.
        if getattr(self.args, "offload_mode", "prompt") != "prompt":
            settings["offload_mode"] = self.args.offload_mode
        if getattr(self.args, "telemetry", "steps") != "steps":
            settings["telemetry"] = self.args.telemetry
        return settings

    def reuse_completed(self, source, manifest):
        source = source.resolve()
        if source == self.output:
            raise ValueError("Resume into a fresh output directory; preserve the source")
        status = json.loads((source / "status.json").read_text())
        if status["state"] not in {"stopped", "complete", "complete_with_failures", "failed"}:
            raise ValueError("Cannot reuse data from a running experiment")
        previous = json.loads((source / "run-config.json").read_text())
        if any((str(previous.get(k)) != str(self.args.model) if k == "model"
                else previous.get(k) != getattr(self.args, k))
               for k in self.validation_settings()):
            raise ValueError("Resume engine settings differ from measured baseline")
        if previous["policy_wait_scale"] != self.args.wait_scale:
            raise ValueError("Resume tool-wait scale differs from measured baseline")
        protected = ["agentic_serving/replay.py", "agentic_serving/policies.py",
                     "agentic_serving/profiles.py", "scripts/replay_experiment.py",
                     "scripts/serve_experiment.py", "scripts/replay_common.py",
                     "scripts/analyze_replay_results.py", "scripts/validate_replay_workload.py"]
        prior_hashes = json.loads((source / "source-hashes.json").read_text())
        for name in protected:
            digest = sha256_file(self.code / name)
            if prior_hashes.get(name) != digest or sha256_file(source / "code" / name) != digest:
                raise ValueError(f"Baseline replay/accounting changed: {name}")
        expected_manifest = json.loads(manifest.read_text())
        if sha256_file(source / "code/workloads/tracelab_128k_32s_seed0.csv") != expected_manifest["output"]["sha256"]:
            raise ValueError("Resume source workload was changed")
        expected = {(s["session_id"], i) for s in expected_manifest["sessions"]
                    for i in range(s["depth"])}
        profile = json.loads((source / "isolated.profile.json").read_text())
        if ("profile" not in status["completed"]
                or profile["workload_sha256"] != expected_manifest["output"]["sha256"]
                or len(profile["rounds"]) != len(expected)
                or {(r["session_id"], r["round_idx"]) for r in profile["rounds"]} != expected):
            raise ValueError("Resume requires a complete profile of the same workload")
        copied = {}
        reuse_policies = getattr(self.args, "reuse_policies", ["fcfs"])
        for stage in ("profile", *dict.fromkeys(reuse_policies)):
            if stage not in status["completed"]:
                continue
            summary, _, requests = analyze(source / stage / "replay.jsonl", manifest, None, None)
            if (summary["requests"]["successful"] != len(expected)
                    or summary["requests"]["failed"]
                    or summary["sessions"]["completed"] != expected_manifest["output"]["sessions"]
                    or {(r["session_id"], r["round_idx"]) for r in requests} != expected):
                raise ValueError(f"Incomplete baseline stage: {stage}")
            shutil.copytree(source / stage, self.output / stage)
            self.state["completed"].append(stage)
            for path in (source / stage).rglob("*"):
                if path.is_file():
                    relative = str(path.relative_to(source))
                    copied[relative] = sha256_file(path)
                    if sha256_file(self.output / relative) != copied[relative]:
                        raise ValueError(f"Resume copy hash mismatch: {relative}")
        for name in ("isolated.profile.json", "scheduler.json"):
            shutil.copy2(source / name, self.output / name)
            copied[name] = sha256_file(source / name)
            if sha256_file(self.output / name) != copied[name]:
                raise ValueError(f"Resume copy hash mismatch: {name}")
        self.profile_path = self.output / "isolated.profile.json"
        self.profile_log = self.output / "profile/replay.jsonl"
        old_config = json.loads(self.config.read_text())
        effective_config = calibrate_config(profile)
        atomic_json(self.config, effective_config)
        atomic_json(self.output / "resume.json", {
            "source": str(source), "reused": self.state["completed"],
            "file_sha256": copied,
            "scheduler_changed": sha256_file(self.code / "agentic_serving/scheduler.py")
                != prior_hashes["agentic_serving/scheduler.py"],
            "note": "Verified complete stages copied independently; replay/accounting unchanged. "
                    "Scheduler policy fixes are recorded by source hashes; historical results retain "
                    "their own events.config.json and source provenance.",
            "calibration": {"previous": old_config, "effective": effective_config,
                            "rule": "aging >= twice longest measured isolated prefill"},
            "effective_config_sha256": sha256_file(self.config),
        })
        self.save(reused=list(self.state["completed"]), resume_from=str(source))
        self.write_comparison()
        self.note(f"Reused completed {self.state['completed']} with verified independent copies; source preserved")

    def require_validation(self):
        if getattr(self.args, "validation_override_reason", None):
            atomic_json(self.output / "validation-override.json", {
                "state": "overridden_by_user", "at": utc_now(),
                "reason": self.args.validation_override_reason,
                "settings": self.validation_settings(),
                "source_hashes": json.loads((self.output / "source-hashes.json").read_text()),
            })
            self.note("Incomplete GPU validation overridden at the user's explicit request: "
                      + self.args.validation_override_reason)
            return
        path = self.args.validation_receipt
        if path is None:
            raise ValueError("Run --validation-only first, then supply --validation-receipt")
        receipt = json.loads(path.read_text())
        if (receipt.get("state") != "passed"
                or receipt.get("source_hashes") != json.loads(
                    (self.output / "source-hashes.json").read_text())
                or receipt.get("settings") != self.validation_settings()):
            raise ValueError("Validation receipt is incomplete or code/engine settings changed")
        self.note(f"Verified GPU regression receipt: {path}")

    def run_validation(self, trace):
        unicode_work, pressure_work = prepare_regressions(
            trace, self.output / "validation-workloads"
        )
        if self.args.reuse_unicode_validation:
            unicode_dir = self.output / "validation_unicode"
            reuse_unicode_validation(
                self.args.reuse_unicode_validation,
                json.loads((self.output / "source-hashes.json").read_text()),
                self.validation_settings(), *unicode_work, unicode_dir,
            )
            self.state["completed"].append("validation_unicode")
            self.note(f"Reused verified Unicode reproducer: {self.args.reuse_unicode_validation}")
        else:
            unicode_dir = self.run_stage("validation_unicode", "fcfs", *unicode_work,
                                         isolated=True)
        records = [json.loads(s) for s in (unicode_dir / "replay.jsonl").read_text().splitlines()]
        separators = sum(r.get("stream_unicode_separators", 0) for r in records)
        if not separators:
            raise ValueError("Unicode regression did not exercise a Unicode separator")
        profile_dir = self.run_stage("validation_profile", "fcfs", *pressure_work,
                                     isolated=True)
        profile = build_profiles(profile_dir / "events.jsonl", pressure_work[1],
                                 "validation_profile")
        profile_path = self.output / "validation.profile.json"
        atomic_json(profile_path, profile)
        atomic_json(self.config, calibrate_config(profile))
        checks = {"unicode_original_rounds": len(records),
                  "unicode_separators": separators, "pressure": {},
                  "unicode_reference": str(self.args.reuse_unicode_validation)
                  if self.args.reuse_unicode_validation else None}
        for policy in POLICIES:
            stage = self.run_stage(f"validation_{policy}", policy, *pressure_work,
                                   profiles=profile_path if policy.endswith("srpt") else None)
            loads = stores = preemptions = 0
            for line in (stage / "events.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "kv_transfer":
                    loads += event["load_jobs"]
                    stores += event["store_jobs"]
                elif event["event"] == "preempt":
                    preemptions += 1
            if not loads or not stores:
                raise ValueError(f"{policy}: pressure test did not exercise CPU KV store/load")
            if policy != "fcfs" and not preemptions:
                raise ValueError(f"{policy}: pressure test did not exercise policy preemption")
            if preemptions > 600:
                raise ValueError(f"{policy}: excessive preemptions ({preemptions} for 60 rounds)")
            checks["pressure"][policy] = {"load_jobs": loads, "store_jobs": stores,
                                           "policy_preemptions": preemptions,
                                           "successful_rounds": 60}
        atomic_json(self.output / "validation.json", {
            "state": "passed", "finished_at": utc_now(), "checks": checks,
            "settings": self.validation_settings(),
            "source_hashes": json.loads((self.output / "source-hashes.json").read_text()),
        })
        self.save(state="complete", activity="validation_passed", finished_at=utc_now())

    def run(self):
        self.snapshot()
        self.preflight()
        trace, manifest = self.workload()
        if getattr(self.args, "offload_comparison", False):
            from offload_comparison import run_comparison
            run_comparison(self, trace, manifest)
            return
        if self.args.validation_only:
            self.run_validation(trace)
            return
        if getattr(self.args, "resume_from", None):
            self.reuse_completed(self.args.resume_from, manifest)
        if getattr(self.args, "blocking_regression_only", False):
            regression = prepare_blocking_regression(trace, self.output / "blocking-workload")
            # This is a shorter validation variant, not comparable to the full reference.
            self.profile_log = None
            policy = getattr(self.args, "blocking_regression_policy", "mlfq")
            self.run_stage(f"blocking_{policy}", policy, *regression)
            self.save(state="complete", activity="blocking_regression_passed", finished_at=utc_now())
            return
        if not self.args.smoke_only:
            self.require_validation()
        if "profile" not in self.state["completed"]:
            smoke_trace, smoke_manifest = prepare_smoke(trace, manifest, self.output / "smoke-workload")
            self.run_stage("smoke", "fcfs", smoke_trace, smoke_manifest, isolated=True)
        if self.args.smoke_only:
            self.save(state="complete", activity="smoke_passed", finished_at=utc_now())
            return
        if "profile" not in self.state["completed"]:
            prof = self.run_stage("profile", "fcfs", trace, manifest, isolated=True)
            profile = build_profiles(prof / "events.jsonl", manifest, "profile")
            self.profile_path = self.output / "isolated.profile.json"
            atomic_json(self.profile_path, profile)
            self.profile_log = prof / "replay.jsonl"
            atomic_json(self.config, calibrate_config(profile))
            self.note("Complete isolated profile built; MLFQ/PLAS parameters calibrated")
        for policy in getattr(self.args, "policies", POLICIES):
            if policy in self.state["completed"]:
                continue
            try:
                self.run_stage(policy, policy, trace, manifest,
                               profiles=self.profile_path if policy.endswith("srpt") else None)
            except TimeoutError as exc:
                # run_stage's finally has stopped this engine and released its
                # mmap. A slow policy must not prevent independent policies
                # from ever running. Engine/protocol errors still stop the run.
                self.failure(policy, exc)
                self.note(f"{policy}: timed out; continuing with a fresh engine for the next policy")
        self.write_comparison()
        self.save(state="complete" if not self.state["failures"] else "complete_with_failures",
                  activity="finished", finished_at=utc_now())

    def write_comparison(self):
        rows = []
        raw = {}
        for policy in POLICIES:
            path = self.output / policy / "metrics.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            raw[policy] = data
            rows.append({"policy": policy, "completed_sessions": data["sessions"]["completed"],
                         "successful_rounds": data["requests"]["successful"],
                         "wall_seconds": data["run_duration_seconds"],
                         "jct_p50_ms": data["sessions"]["jct_from_release_ms"]["p50"],
                         "jct_p95_ms": data["sessions"]["jct_from_release_ms"]["p95"],
                         "ttft_p50_ms": data["requests"]["ttft_ms"]["p50"],
                         "tpot_p50_ms": data["requests"]["tpot_ms"]["p50"],
                         "tokens_per_second": data["throughput"]["output_tokens_per_second"],
                         "jain_fairness": data["sessions"]["jain_fairness_inverse_slowdown"]})
        atomic_json(self.output / "comparison.json", raw)
        write_csv(self.output / "comparison.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path(
        "/mnt/data2/rssun/cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/"
        "snapshots/0e9e39f249a16976918f6564b8830bc894c89659"))
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--gpu-kv-gib", type=float, default=48)
    parser.add_argument("--cpu-kv-gib", type=float, default=64)
    parser.add_argument("--max-seqs", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--wait-scale", type=float, default=1)
    parser.add_argument("--startup-timeout", type=float, default=1200)
    parser.add_argument("--profile-timeout", type=float, default=21600)
    parser.add_argument("--policy-timeout", type=float, default=10800)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--offload-mode", choices=("prompt", "all"), default="prompt")
    parser.add_argument("--telemetry", choices=("steps", "aggregate"), default="steps")
    parser.add_argument("--offload-comparison", action="store_true",
                        help="Validate full KV offload then run online policies with fixed prior parameters")
    parser.add_argument("--fixed-scheduler-config", type=Path,
                        help="Keep policy parameters fixed for the offload ablation; do not reuse profiles")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--validation-receipt", type=Path)
    parser.add_argument("--validation-override-reason",
                        help="Record an explicit user instruction to run before validation completes")
    parser.add_argument("--reuse-unicode-validation", type=Path,
                        help="Reuse a passed reproducer with identical client/engine code")
    parser.add_argument("--resume-from", type=Path,
                        help="Reuse verified completed profile/FCFS into a fresh output directory")
    parser.add_argument("--reuse-policies", nargs="+", choices=POLICIES, default=["fcfs"],
                        help="Additional completed policies to preserve from --resume-from; "
                             "copies historical results with their original configuration")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--blocking-regression-only", action="store_true",
                        help="Validate a policy using mixed context sizes from the real workload")
    parser.add_argument("--blocking-regression-policy", choices=("mlfq", "plas"), default="mlfq")
    args = parser.parse_args()
    for name in ("gpu_kv_gib", "cpu_kv_gib", "wait_scale", "startup_timeout",
                 "profile_timeout", "policy_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"Invalid {name}")
    lock_path = ROOT / "results/gpu0-experiment.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = Supervisor(args)

        def interrupted(signum, _frame):
            raise InterruptedError(f"Received signal {signum}")

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        try:
            runner.run()
        except (KeyboardInterrupt, InterruptedError) as exc:
            runner.save(state="stopped", error=str(exc), finished_at=utc_now())
        except BaseException as exc:
            runner.failure(runner.state["stage"], exc)
            runner.save(state="failed", activity="stopped", finished_at=utc_now())
            raise
        finally:
            stop_process(runner.client)
            stop_process(runner.server)
            shutil.rmtree(runner.runtime_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
