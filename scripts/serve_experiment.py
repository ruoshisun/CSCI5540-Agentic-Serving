#!/usr/bin/env python3
"""Launch vLLM 0.28.0 with a common engine configuration and one policy."""

import argparse
import dataclasses
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_serving.policies import POLICIES, PolicyConfig


CLASSES = {
    "fcfs": "FCFSScheduler", "mlfq": "MLFQScheduler", "plas": "PLASScheduler",
    "request_srpt": "RequestSRPTScheduler", "session_srpt": "SessionSRPTScheduler",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=sorted(POLICIES), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--long-prefill-token-threshold", type=int, default=512)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-cache-gib", type=float,
                        help="Fixed GPU KV allocation; overrides automatic sizing")
    parser.add_argument("--cpu-kv-gib", type=float, default=0,
                        help="Native CPU KV offload capacity in GiB")
    parser.add_argument("--offload-mode", choices=("prompt", "all"), default="prompt",
                        help="Native CPU offload eligibility: prompt or prompt+decode")
    parser.add_argument("--telemetry", choices=("steps", "aggregate"), default="steps",
                        help="Aggregate counters avoid per-step JSON logging")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = PolicyConfig.load(str(args.config) if args.config else None)
    profile = str(args.profiles.resolve()) if args.profiles else cfg.profile_path
    if args.policy.endswith("srpt") != bool(profile):
        parser.error("Only SRPT policies require --profiles")
    if profile and not Path(profile).is_file():
        parser.error(f"Service profile not found: {profile}")
    cfg = dataclasses.replace(cfg, profile_path=profile,
                              event_log=str(args.events.resolve()))
    cfg_path = args.events.resolve().with_suffix(".config.json")
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model,
        "--served-model-name", "agentic-model", "--dtype", "bfloat16",
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--long-prefill-token-threshold", str(args.long_prefill_token_threshold),
        "--gpu-memory-utilization", "0.9", "--enable-chunked-prefill",
        "--enable-prefix-caching", "--enable-prompt-tokens-details",
        "--no-async-scheduling", "--generation-config", "vllm",
        "--scheduling-policy", "fcfs" if args.policy == "fcfs" else "priority",
        "--scheduler-cls", "agentic_serving.scheduler." + CLASSES[args.policy],
        "--port", str(args.port),
    ]
    if args.kv_cache_gib is not None:
        if args.kv_cache_gib <= 0:
            parser.error("--kv-cache-gib must be positive")
        command += ["--kv-cache-memory-bytes", str(int(args.kv_cache_gib * 2**30))]
    if args.cpu_kv_gib:
        if args.cpu_kv_gib < 0:
            parser.error("--cpu-kv-gib must be nonnegative")
        command += ["--kv-offloading-size", str(args.cpu_kv_gib),
                    "--kv-offloading-backend", "native",
                    "--kv-transfer-config", json.dumps({
                        "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "offload_prompt_only": args.offload_mode == "prompt",
                        },
                    })]
    elif args.offload_mode == "all":
        parser.error("--offload-mode all requires --cpu-kv-gib > 0")
    if args.enforce_eager:
        command += ["--enforce-eager"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["AGENTIC_SCHED_CONFIG"] = str(cfg_path)
    env["AGENTIC_TELEMETRY"] = args.telemetry
    print(json.dumps(dataclasses.asdict(cfg), indent=2))
    print("AGENTIC_SCHED_CONFIG=" + shlex.quote(str(cfg_path)), flush=True)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if args.events.exists():
        parser.error("Choose a new --events path for each engine launch")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("x") as stream:
        json.dump(dataclasses.asdict(cfg), stream, indent=2)
        stream.write("\n")
    os.chdir(ROOT)
    # Replace the launcher so the supervisor owns the actual API server PID.
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
