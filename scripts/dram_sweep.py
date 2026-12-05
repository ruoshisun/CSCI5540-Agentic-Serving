#!/usr/bin/env python3
"""Run a prepared capacity sweep after the prerequisite finishes; one GPU0 lock."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import signal

from overnight_experiments import ROOT, Supervisor, atomic_json, stop_process, utc_now
from offload_comparison import check_stage
from replay_common import sha256_file
from analyze_replay_results import write_csv
from validate_replay_workload import validate


def load_plan(path):
    plan = json.loads(path.read_text())
    if plan.get("schema") != "dram-capacity-sweep-v1":
        raise ValueError("Unsupported sweep plan")
    for key in ("trace", "manifest", "prerequisite"):
        plan[key] = str(ROOT / plan[key])
    trace, manifest = Path(plan["trace"]), Path(plan["manifest"])
    if (sha256_file(trace) != plan["workload_sha256"]
            or sha256_file(manifest) != plan["manifest_sha256"]
            or not validate(trace, plan["settings"]["max_model_len"], manifest)["valid"]):
        raise ValueError("Sweep workload/manifest changed or is invalid")
    if plan["settings"]["offload_mode"] != "all" or plan["settings"]["telemetry"] != "aggregate":
        raise ValueError("Sweep needs full offload and aggregate telemetry")
    names = [c["name"] for c in plan["cells"]]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Cell names must be nonempty and unique")
    pairs = {(c["cpu_kv_gib"], c["policy"]) for c in plan["cells"]}
    if (len(pairs) != len(names) or pairs != {
            (c, p) for c in plan["capacities_gib"] for p in ("fcfs", "mlfq", "plas")}):
        raise ValueError("Sweep must contain one cell per capacity/policy pair")
    for name in ("policy_timeout", "startup_timeout"):
        if not math.isfinite(plan[name]) or plan[name] <= 0:
            raise ValueError(f"Invalid {name}")
    for cell in plan["cells"]:
        capacity = cell["cpu_kv_gib"]
        if (not math.isfinite(capacity) or capacity <= 0
                or cell["policy"] not in {"fcfs", "mlfq", "plas"}
                or Path(cell["name"]).name != cell["name"]
                or cell["name"] in {".", ".."}):
            raise ValueError("Invalid sweep cell")
    for f, expected in plan["source_hashes"].items():
        if sha256_file(ROOT / f) != expected:
            raise ValueError(f"Serving/measurement source changed since preparation: {f}")
    return plan


def require_prerequisite(plan):
    """Read-only guard; never waits, starts work, or signals the current run."""
    prior = Path(plan["prerequisite"])
    status = json.loads((prior / "status.json").read_text())
    if (status.get("state") != "complete" or status.get("failures")
            or status.get("server_pid") or status.get("replay_pid")):
        raise ValueError("Prerequisite is not successfully finished; no sweep launched")
    if not {"fcfs", "mlfq", "plas"}.issubset(status.get("completed", [])):
        raise ValueError("Prerequisite lacks completed FCFS/MLFQ/PLAS")
    receipt = json.loads((prior / "offload-validation.json").read_text())
    if receipt.get("state") != "passed":
        raise ValueError("Prerequisite full-offload validation did not pass")
    hashes = json.loads((prior / "source-hashes.json").read_text())
    for f, digest in plan["source_hashes"].items():
        if hashes.get(f) != digest or sha256_file(prior / "code" / f) != digest:
            raise ValueError(f"Serving source differs from validated prerequisite: {f}")
    if json.loads((prior / "scheduler.json").read_text()) != plan["fixed_scheduler_config"]:
        raise ValueError("Policy parameters differ from the prerequisite")
    reference = json.loads((prior / "run-config.json").read_text())
    if any(reference.get(k) != v for k, v in plan["settings"].items()):
        raise ValueError("Fixed engine settings differ from the prerequisite")
    for policy in ("fcfs", "mlfq", "plas"):
        m = json.loads((prior / policy / "metrics.json").read_text())
        if (m["requests"]["successful"] != 659 or m["requests"]["failed"]
                or m["sessions"]["completed"] != 32):
            raise ValueError(f"Prerequisite {policy} result is incomplete")
    return status


def collect_results(output, plan):
    rows = []
    for cell in plan["cells"]:
        directory = output / cell["name"]
        if not (directory / "telemetry-summary.json").exists() or not (directory / "metrics.json").exists():
            continue
        m = json.loads((directory / "metrics.json").read_text())
        t = json.loads((directory / "telemetry-summary.json").read_text())
        c = t["totals"]
        row = {"cell": cell["name"], "cpu_kv_gib": cell["cpu_kv_gib"], "policy": cell["policy"],
               "sessions": m["sessions"]["completed"], "rounds": m["requests"]["successful"],
               "wall_seconds": m["run_duration_seconds"],
               "jct_mean_ms": m["sessions"]["jct_from_release_ms"]["mean"],
               "jct_p50_ms": m["sessions"]["jct_from_release_ms"]["p50"],
               "jct_p95_ms": m["sessions"]["jct_from_release_ms"]["p95"],
               "ttft_p50_ms": m["requests"]["ttft_ms"]["p50"],
               "output_tokens_per_second": m["throughput"]["output_tokens_per_second"],
               "mean_nonempty_batch_size": t["mean_nonempty_batch_size"],
               "instrumentation_fraction": t["instrumentation_fraction_of_execution_windows"]}
        for key in ("preemptions", "recomputed_prompt_tokens", "recomputed_history_tokens",
                    "dram_load_bytes", "dram_store_bytes", "dram_load_seconds", "dram_store_seconds",
                    "dram_evicted_chunks", "resume_gpu_prompt_hit_tokens", "resume_gpu_history_hit_tokens",
                    "resume_dram_prompt_hit_tokens", "resume_dram_history_hit_tokens",
                    "all_calls_no_progress_window_ms"):
            row[key] = c.get(key, 0)
        row["dram_evicted_bytes"] = row["dram_evicted_chunks"] * t["dram"]["chunk_bytes"]
        rows.append(row)
    baselines = {r["cpu_kv_gib"]: r for r in rows if r["policy"] == "fcfs"}
    for row in rows:
        baseline = baselines.get(row["cpu_kv_gib"])
        for key in ("wall_seconds", "jct_mean_ms", "jct_p50_ms"):
            row[key + "_relative_to_fcfs"] = row[key] / baseline[key] if baseline and baseline[key] else None
    rows.sort(key=lambda r: (r["cpu_kv_gib"], r["policy"]))
    atomic_json(output / "sweep-comparison.json", rows)
    if rows:
        write_csv(output / "sweep-comparison.csv", rows)
    return rows


class SweepSupervisor(Supervisor):
    def __init__(self, args, plan):
        self.plan = plan
        super().__init__(args)

    def workload(self):
        return (self.code / "workloads/dram-sweep.csv",
                self.code / "workloads/dram-sweep.manifest.json")

    def snapshot(self):
        super().snapshot()
        trace, manifest = self.workload()
        shutil.copy2(self.plan["trace"], trace)
        shutil.copy2(self.plan["manifest"], manifest)
        atomic_json(self.output / "sweep-plan.json", self.plan)
        atomic_json(self.config, self.plan["fixed_scheduler_config"])
        atomic_json(self.output / "source-hashes.json", {
            str(p.relative_to(self.code)): sha256_file(p)
            for p in self.code.rglob("*") if p.is_file()})

    def write_comparison(self):
        collect_results(self.output, self.plan)

    def run(self):
        require_prerequisite(self.plan)
        self.snapshot()
        self.preflight()
        trace, manifest = self.workload()
        expected = self.plan["workload_summary"]
        for index, cell in enumerate(self.plan["cells"]):
            self.check_stop()
            self.args.cpu_kv_gib = cell["cpu_kv_gib"]
            self.save(cell_index=index + 1, cells_total=len(self.plan["cells"]),
                      cpu_kv_gib=cell["cpu_kv_gib"])
            try:
                directory = self.run_stage(cell["name"], cell["policy"], trace, manifest)
                t = check_stage(directory)
                if (t["engine_signature"]["kv_offloading_size"] != cell["cpu_kv_gib"]
                        or t["finished_call_records"] != expected["rounds"]
                        or t["active_requests_at_last_snapshot"]):
                    raise ValueError("Sweep capacity or telemetry completion mismatch")
            except TimeoutError as exc:
                self.failure(cell["name"], exc)
            self.write_comparison()
        self.save(state="complete" if not self.state["failures"] else "complete_with_failures",
                  activity="finished", finished_at=utc_now())


def runner_args(plan, output, policy_timeout=None):
    settings = dict(plan["settings"])
    settings["model"] = Path(settings["model"])
    return argparse.Namespace(**settings, output=output,
                              policies=["fcfs", "mlfq", "plas"], port=18080,
                              cpu_kv_gib=plan["cells"][0]["cpu_kv_gib"],
                              policy_timeout=policy_timeout or plan["policy_timeout"],
                              startup_timeout=plan["startup_timeout"], profile_timeout=21600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-timeout", type=float)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    require_prerequisite(plan)
    if args.policy_timeout is not None and (not math.isfinite(args.policy_timeout) or args.policy_timeout <= 0):
        parser.error("--policy-timeout must be finite and positive")
    with (ROOT / "results/gpu0-experiment.lock").open("a+") as lock:
        # Same lock as the current experiment; never wait behind or interrupt it.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner = SweepSupervisor(runner_args(plan, args.output, args.policy_timeout), plan)

        def interrupt(signum, frame):
            raise InterruptedError(f"Received signal {signum}")

        signal.signal(signal.SIGTERM, interrupt)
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
