"""Gated full-KV-offload ablation using the existing detached supervisor."""

import json
from pathlib import Path

from overnight_experiments import atomic_json, prepare_smoke, utc_now, write_validation_workload
from replay_common import sha256_file
from telemetry_summary import summarize_telemetry


def pressure_workload(directory):
    rows = []
    for i in range(8):
        for idx in range(2):
            rows.append({"session_id": f"kvcheck{i:02d}", "arrival_time": i * 40,
                         "round_idx": idx, "prefix_len": 0 if idx == 0 else 1280,
                         "input_len": 1024 if idx == 0 else 512,
                         "output_len": 256 if idx == 0 else 32,
                         "tool_wait_after_ms": 1000 if idx == 0 else 0})
    return write_validation_workload(directory, "decode_pressure", rows)


def check_stage(directory):
    report = summarize_telemetry(directory)
    if report["engine_signature"]["offload_prompt_only"] is not False:
        raise ValueError("Full KV offload is not enabled in the engine")
    if report["totals"].get("new_output_tokens", 0) != report["expected_output_tokens"]:
        raise ValueError("Telemetry output-token count disagrees with replay")
    if report["instrumentation_fraction_of_execution_windows"] > 0.02:
        raise ValueError("Instrumentation overhead exceeded 2% of execution windows")
    return report


def run_comparison(runner, trace, manifest):
    args = runner.args
    if args.offload_mode != "all" or args.telemetry != "aggregate":
        raise ValueError("Offload comparison requires --offload-mode all --telemetry aggregate")
    if not args.fixed_scheduler_config or args.resume_from:
        raise ValueError("Provide --fixed-scheduler-config; old mode profiles/results cannot be resumed")
    if any(p not in {"fcfs", "mlfq", "plas"} for p in args.policies):
        raise ValueError("This ablation runs online policies only; oracle profiles require a separate new run")
    source = args.fixed_scheduler_config.resolve()
    config = json.loads(source.read_text())
    if config.get("profile_path"):
        raise ValueError("Fixed parameters must not reference oracle profiles")
    atomic_json(runner.config, config)
    atomic_json(runner.output / "ablation.json", {
        "offload_mode": "prompt+decode", "parameter_source": str(source),
        "parameter_sha256": sha256_file(source), "fixed_parameters": config,
        "workload_sha256": sha256_file(trace), "fresh_server_per_policy": True,
        "normalized_slowdown_reference": None,
        "note": "Prior profile used only to fix policy parameters; no old-mode service/fairness reference.",
    })
    hashes = json.loads((runner.output / "source-hashes.json").read_text())
    settings = runner.validation_settings()
    if args.validation_receipt:
        receipt = json.loads(args.validation_receipt.read_text())
        if (receipt.get("state") != "passed" or receipt.get("settings") != settings
                or receipt.get("source_hashes") != hashes):
            raise ValueError("Offload validation receipt differs from this code/configuration")
    else:
        smoke = prepare_smoke(trace, manifest, runner.output / "smoke-workload")
        runner.run_stage("smoke", "fcfs", *smoke)
        smoke_report = check_stage(runner.output / "smoke")
        variant = pressure_workload(runner.output / "validation-workloads")
        names = ("gpu_kv_gib", "cpu_kv_gib", "max_seqs", "batch_tokens", "chunk_tokens",
                 "max_model_len", "policy_timeout")
        original = {n: getattr(args, n) for n in names}
        checks = {"smoke": smoke_report}
        try:
            # CPU can retain the first-round working set while GPU cannot.
            # Second-round growth then exceeds CPU capacity and exercises LRU.
            args.gpu_kv_gib, args.cpu_kv_gib = 0.5, 1.5
            args.max_seqs, args.batch_tokens, args.chunk_tokens = 2, 512, 256
            args.max_model_len = 4096
            args.policy_timeout = min(args.policy_timeout, 600)
            for policy in ("mlfq", "plas"):
                stage = "validation_" + policy
                runner.run_stage(stage, policy, *variant)
                report = check_stage(runner.output / stage)
                totals = report["totals"]
                if not all(totals.get(n, 0) > 0 for n in (
                        "preemptions", "dram_evicted_chunks", "dram_load_bytes", "dram_store_bytes")):
                    raise ValueError("Pressure validation did not exercise preemption, load/store and eviction")
                checks[stage] = report
        finally:
            for name, value in original.items():
                setattr(args, name, value)
        atomic_json(runner.output / "offload-validation.json", {
            "state": "passed", "at": utc_now(), "settings": settings,
            "source_hashes": hashes, "checks": checks,
            "pressure_variant": {"gpu_kv_gib": 0.5, "cpu_kv_gib": 1.5,
                                 "max_model_len": 4096, "max_seqs": 2,
                                 "batch_tokens": 512, "chunk_tokens": 256},
        })
    if args.validation_only:
        runner.save(state="complete", activity="offload_validation_passed", finished_at=utc_now())
        return
    for policy in args.policies:
        try:
            runner.run_stage(policy, policy, trace, manifest)
            check_stage(runner.output / policy)
        except TimeoutError as exc:
            runner.failure(policy, exc)
    runner.write_comparison()
    runner.save(state="complete" if not runner.state["failures"] else "complete_with_failures",
                activity="finished", finished_at=utc_now())
