"""vLLM 0.28.0 schedulers loaded with --scheduler-cls.

Priority changes use vLLM's own recompute preemption. All calls in a batch
receive the full active execution-window duration, not a division by batch size.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import vllm
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import create_request_queue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from agentic_serving.policies import PolicyConfig, PolicyState, ServiceProfiles
from agentic_serving.plas import PLASPolicyState
from agentic_serving.telemetry import AggregateTelemetry


def engine_signature(config, block_size: int) -> dict:
    """Fields that must match the isolated reference and policy comparisons."""
    model, sched, cache = (
        config.model_config, config.scheduler_config, config.cache_config
    )
    extra = (config.kv_transfer_config.kv_connector_extra_config
             if config.kv_transfer_config else {})
    return {
        "vllm": vllm.__version__, "model": model.model,
        "revision": model.revision, "dtype": str(model.dtype),
        "max_model_len": model.max_model_len,
        "enforce_eager": model.enforce_eager,
        "tensor_parallel_size": config.parallel_config.tensor_parallel_size,
        "max_num_seqs": sched.max_num_seqs,
        "max_num_batched_tokens": sched.max_num_batched_tokens,
        "max_num_scheduled_tokens": sched.max_num_scheduled_tokens,
        "long_prefill_token_threshold": sched.long_prefill_token_threshold,
        "enable_chunked_prefill": sched.enable_chunked_prefill,
        "enable_prefix_caching": cache.enable_prefix_caching,
        "cache_dtype": cache.cache_dtype, "block_size": block_size,
        "gpu_memory_utilization": cache.gpu_memory_utilization,
        "kv_cache_memory_bytes": cache.kv_cache_memory_bytes,
        "kv_offloading_size": cache.kv_offloading_size,
        "kv_offloading_backend": cache.kv_offloading_backend,
        "offload_prompt_only": extra.get("offload_prompt_only", True),
        "scheduler_reserve_full_isl": sched.scheduler_reserve_full_isl,
        "watermark": sched.watermark,
    }


class ExperimentScheduler(Scheduler):
    POLICY = "fcfs"

    def __init__(self, *args, **kwargs):
        config = kwargs.get("vllm_config", args[0] if args else None)
        if vllm.__version__.split("+")[0] != "0.28.0":
            raise ValueError("Experiment schedulers require vLLM 0.28.0")
        if config.scheduler_config.async_scheduling:
            raise ValueError("Set --no-async-scheduling for measured service")
        if config.max_concurrent_batches != 1:
            raise ValueError("Only one in-flight batch is supported (PP=1)")
        if config.parallel_config.data_parallel_size != 1:
            raise ValueError("Use one logical engine (DP=1)")
        if config.speculative_config is not None or config.lora_config is not None:
            raise ValueError("Disable speculative decoding and LoRA")
        transfer = config.kv_transfer_config
        if transfer is not None and (
            transfer.kv_connector != "OffloadingConnector"
            or transfer.kv_role != "kv_both"
            or config.cache_config.kv_offloading_backend != "native"
            or not config.cache_config.kv_offloading_size
        ):
            raise ValueError("Only native local CPU KV offloading is supported")
        if config.ec_transfer_config is not None:
            raise ValueError("EC connectors are unsupported")
        expected = "fcfs" if self.POLICY == "fcfs" else "priority"
        if config.scheduler_config.policy != expected:
            raise ValueError(f"{self.POLICY} needs --scheduling-policy {expected}")
        super().__init__(*args, **kwargs)
        self.experiment_config = PolicyConfig.load(os.getenv("AGENTIC_SCHED_CONFIG"))
        cfg = self.experiment_config
        profiles = ServiceProfiles.load(cfg.profile_path) if cfg.profile_path else None
        if self.POLICY not in {"request_srpt", "session_srpt"} and profiles:
            raise ValueError("Online policies must not load oracle profiles")
        signature = engine_signature(config, self.cache_config.block_size)
        if profiles and profiles.engine_signature != signature:
            raise ValueError("Engine configuration differs from isolated profiles")
        state_class = PLASPolicyState if self.POLICY == "plas" else PolicyState
        self.policy_state = state_class(self.POLICY, cfg, profiles)
        self._clock = time.monotonic
        self._run_id = None
        self._pending: dict | None = None
        self._deferred_finished: dict = {}
        self._metadata: dict[str, dict] = {}
        self._resident_progress: dict[str, tuple[int, int]] = {}
        self._execution_started = 0.0
        self._event_file = None
        self._idle_since = None
        self._last_idle_snapshot = None
        self._needs_kv_drain = False
        self.telemetry = None
        if cfg.event_log:
            path = Path(cfg.event_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._event_file = path.open("a", buffering=1)
        if os.getenv("AGENTIC_TELEMETRY") == "aggregate":
            self.telemetry = AggregateTelemetry(self._emit)
            kv_config = kwargs.get("kv_cache_config", args[1] if len(args) > 1 else None)
            self.telemetry.attach(self, kv_config)
        self._emit("engine", engine_signature=signature,
                   service_clock="engine_step_wall_ms", policy=self.POLICY,
                   telemetry="aggregate-v1" if self.telemetry else "steps")
        if self.POLICY == "plas":
            self._emit("plas_anti_starvation", rule="program_wait_service_ratio_v1",
                       beta=self.policy_state.STARVATION_RATIO,
                       minimum_idle_ms=cfg.starvation_ms)

    def _emit(self, event: str, **fields):
        if self._event_file:
            self._event_file.write(json.dumps({"event": event, **fields}) + "\n")

    def add_request(self, request):
        if (request.resumable or request.has_encoder_inputs
                or request.use_structured_output or request.pooling_params is not None):
            raise ValueError("Only non-resumable text generation is supported")
        metadata = request.sampling_params.extra_args or {}
        sid, idx = metadata.get("as_session_id"), metadata.get("as_round_idx")
        if not isinstance(sid, str) or not sid or type(idx) is not int or idx < 0:
            raise ValueError("Supply as_session_id and as_round_idx in vllm_xargs")
        if not metadata.get("as_run_id") or not metadata.get("as_workload_sha256"):
            raise ValueError("Supply as_run_id and as_workload_sha256 in vllm_xargs")
        if self._run_id is not None and self._run_id != metadata["as_run_id"]:
            raise ValueError("Restart the engine between experiment runs")
        self._run_id = metadata["as_run_id"]
        self.policy_state.add(
            request.request_id, sid, idx, request.num_prompt_tokens,
            request.max_tokens, request.arrival_time, self._clock(),
            metadata["as_workload_sha256"],
        )
        self._metadata[request.request_id] = dict(metadata)
        if self.telemetry:
            self.telemetry.add(request)
        self._emit("arrive", request_id=request.request_id, session_id=sid,
                   round_idx=idx, prompt_len=request.num_prompt_tokens,
                   output_len=request.max_tokens, metadata=metadata)
        super().add_request(request)

    def _rank_ready(self, now: float):
        deferred = []
        for promotion in self.policy_state.age(now) or ():
            self._emit("boost", **promotion)
        # Rebuild heaps after changing priorities; mutating heap keys alone is invalid.
        ready = [r for r in self.requests.values() if r.status in {
            RequestStatus.WAITING, RequestStatus.PREEMPTED, RequestStatus.RUNNING
        }]
        ready.sort(key=lambda r: self.policy_state.key(r.request_id))
        for rank, request in enumerate(ready):
            request.priority = rank
        waiting = [r for r in ready if r.status != RequestStatus.RUNNING]
        # Keep resident calls when the desired batch fits: order within one
        # forward pass is immaterial, and evicting them would cause needless
        # recomputation. Under token pressure, enforce admission order as well.
        if waiting and self.pause_state == PauseState.UNPAUSED:
            first_waiting = waiting[0].priority
            desired = ready[:self.max_num_running_reqs]
            desired_ids = {r.request_id for r in desired}
            limit = self.scheduler_config.long_prefill_token_threshold
            demand = sum(min(
                max(1, r.num_tokens_with_spec - r.num_computed_tokens),
                limit if limit > 0 else self.max_num_scheduled_tokens,
            ) for r in desired)
            token_pressure = demand > self.max_num_scheduled_tokens
            for request in list(self.running):
                state = self.policy_state.calls[request.request_id]
                admitted_at = self._resident_progress.get(request.request_id)
                # A resumed request must recover its previous KV frontier and
                # advance before another policy eviction. Charging recompute
                # time still demotes it, but evicting it during that recovery
                # can cycle forever without producing a new token.
                if admitted_at is None or (
                    state.prompt_done, state.output_done
                ) <= admitted_at:
                    continue
                if (request.request_id not in desired_ids or
                        (token_pressure and request.priority > first_waiting)):
                    self.running.remove(request)
                    self._preempt_request(request, now)
                    # Native memory preemption never resumes victims in the
                    # same scheduling step. Preserve that contract for policy
                    # preemption too: otherwise a fresh offload LOAD can be
                    # mistaken for a pending STORE while flushing the victim.
                    self.waiting.remove_request(request)
                    deferred.append(request)
                    self._emit("preempt", request_id=request.request_id,
                               reason="policy", policy=self.POLICY)
        self.running.sort(key=lambda r: r.priority)
        for attr in ("waiting", "skipped_waiting"):
            old = getattr(self, attr)
            new = create_request_queue(self.policy)
            for request in old:
                new.add_request(request)
            setattr(self, attr, new)
        return deferred

    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        if self.telemetry:
            self.telemetry.preempt(request)
        self._resident_progress.pop(request.request_id, None)
        return super()._preempt_request(request, timestamp, drop_stale_output)

    def _select_waiting_queue_for_scheduling(self):
        # Priority admission can fail at the fresh queue head while completed
        # async loads in skipped_waiting pin the memory it needs. With no
        # running request there is nobody to release those blocks. Drain a
        # completed KV holder first; native promotion and allocation still run.
        if (self.POLICY != "fcfs" and self._needs_kv_drain
                and not self.running and self.skipped_waiting
                and any(r.request_id in self.finished_recving_kv_req_ids
                        or (r.status in {RequestStatus.WAITING, RequestStatus.PREEMPTED}
                            and r.num_computed_tokens > 0)
                        for r in self.skipped_waiting)):
            self._emit("kv_drain", skipped_head=self.skipped_waiting.peek_request().request_id)
            return self.skipped_waiting
        return super()._select_waiting_queue_for_scheduling()

    def _check_idle(self, output):
        if output.total_num_scheduled_tokens or not self.requests:
            self._idle_since = self._last_idle_snapshot = None
            return
        now = self._clock()
        if self._idle_since is None:
            self._idle_since = now
        duration = now - self._idle_since
        if duration < 5:
            return
        if self._last_idle_snapshot is None or now - self._last_idle_snapshot >= 30:
            self._last_idle_snapshot = now
            self._emit("idle", duration_s=duration,
                       free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),
                       running=[r.request_id for r in self.running],
                       finished_recving=sorted(self.finished_recving_kv_req_ids),
                       queues={name: [{"request_id": r.request_id,
                                      "status": r.status.name, "priority": r.priority,
                                      "computed": r.num_computed_tokens,
                                      "prompt": r.num_prompt_tokens}
                                     for r in getattr(self, name)]
                               for name in ("waiting", "skipped_waiting")})
        if duration >= 180:
            raise RuntimeError(f"No model work for {duration:.1f}s with pending requests; "
                               "see idle snapshots in the scheduler event log")

    def schedule(self, throttle_prefills: bool = False):
        if self._pending is not None:
            raise RuntimeError("Previous step has not completed; async is unsupported")
        deferred = (self._rank_ready(self._clock())
                    if self.POLICY != "fcfs" else [])
        try:
            output = super().schedule(throttle_prefills)
        finally:
            for request in deferred:
                self.waiting.add_request(request)
        meta = output.kv_connector_metadata
        if self.telemetry and meta is not None:
            self.telemetry.totals["dram_load_jobs_scheduled"] += len(meta.load_jobs)
            self.telemetry.totals["dram_store_jobs_scheduled"] += len(meta.store_jobs)
        if self.connector is not None and meta is not None and not self.telemetry:
            self._emit("kv_transfer", load_jobs=len(meta.load_jobs),
                       store_jobs=len(meta.store_jobs),
                       jobs_to_flush=len(meta.jobs_to_flush or ()))
        self._needs_kv_drain = not output.total_num_scheduled_tokens and not (
            meta is not None and (meta.load_jobs or meta.store_jobs or meta.jobs_to_flush)
        )
        self._check_idle(output)
        self._pending = {
            rid: (self.requests[rid],
                  min(self.requests[rid].num_computed_tokens - count,
                      self.requests[rid].num_prompt_tokens),
                  self.requests[rid].num_output_tokens,
                  self.requests[rid].num_computed_tokens - count, count)
            for rid, count in output.num_scheduled_tokens.items()
        }
        for rid in self._pending:
            state = self.policy_state.calls[rid]
            self._resident_progress.setdefault(rid, (state.prompt_done, state.output_done))
        self._execution_started = self._clock()
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        # Starts after schedule(), ends before scheduler output processing.
        # Includes executor IPC/host overhead; it is not CUDA kernel time.
        end = self._clock()
        elapsed_ms = (end - self._execution_started) * 1000
        if self._pending is None:
            raise RuntimeError("Output without a pending scheduling step")
        pending = self._pending
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self.telemetry:
            self.telemetry.step(pending, elapsed_ms)
        records = []
        for rid, (request, prompt_start, output_start, _, _) in pending.items():
            prompt_end = min(request.num_computed_tokens, request.num_prompt_tokens)
            output_end = request.num_output_tokens
            self.policy_state.charge(rid, elapsed_ms, prompt_end, output_end, end)
            state = self.policy_state.calls[rid]
            if not self.telemetry:
                records.append({
                "request_id": rid, "session_id": state.session_id,
                "round_idx": state.round_idx,
                "prompt_start": prompt_start, "prompt_end": prompt_end,
                "output_start": output_start, "output_end": output_end,
                "elapsed_ms": elapsed_ms, "service_ms": state.service_ms,
                "level": state.level, "num_preemptions": request.num_preemptions,
                })
        if not self.telemetry:
            self._emit("step", calls=records, elapsed_ms=elapsed_ms)
        self._pending = None
        for request in list(self._deferred_finished.values()):
            self._finish_policy_request(request)
        self._deferred_finished.clear()
        if self.telemetry:
            self.telemetry.flush(force=not self.requests)
        return outputs

    def _finish_policy_request(self, request):
        rid = request.request_id
        if self.POLICY == "plas":
            self.policy_state.account_wait(rid, self._clock())
        self._resident_progress.pop(rid, None)
        state = self.policy_state.finish(rid)
        counters = self.telemetry.finish(rid) if self.telemetry else None
        self._emit("finish", request_id=rid, session_id=state.session_id,
                   round_idx=state.round_idx, service_ms=state.service_ms,
                   output_len=request.num_output_tokens,
                   status=request.status.name,
                   num_preemptions=request.num_preemptions,
                   counters=counters,
                   metadata=self._metadata.pop(rid))

    def _free_request(self, request, delay_free_blocks=False):
        # An abort can arrive after execution but before update_from_output.
        # Keep its policy state until that step's service has been charged.
        if self._pending is not None:
            self._deferred_finished[request.request_id] = request
        else:
            self._finish_policy_request(request)
        return super()._free_request(request, delay_free_blocks)

    def shutdown(self):
        super().shutdown()
        if self.telemetry:
            self.telemetry.flush(force=True)
        if self._event_file:
            self._event_file.close()


class FCFSScheduler(ExperimentScheduler):
    POLICY = "fcfs"


class MLFQScheduler(ExperimentScheduler):
    POLICY = "mlfq"


class PLASScheduler(ExperimentScheduler):
    POLICY = "plas"


class RequestSRPTScheduler(ExperimentScheduler):
    POLICY = "request_srpt"


class SessionSRPTScheduler(ExperimentScheduler):
    POLICY = "session_srpt"
