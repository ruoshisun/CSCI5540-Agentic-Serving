"""Constant-size hot-path counters; no token/KV scans, tensors, or CUDA sync.

Counters describe physical execution intervals and successful cache admissions.
Transfer time comes from native worker completion reports and can overlap compute.
"""

from collections import Counter
import time


def overlap(start, end, low, high):
    return max(0, min(end, high) - max(start, low))


class AggregateTelemetry:
    def __init__(self, emit, interval=5.0):
        self.emit = emit
        self.interval = interval
        self.last_emit = time.monotonic()
        self.totals = Counter()
        self.batch_sizes = Counter()
        self.batch_time_ms = Counter()
        self.calls = {}
        self.manager = None
        self.chunk_bytes = 0
        self.chunk_tokens = 0
        self.overhead_ms = 0.0
        self._external = {}

    def add(self, request):
        self.calls[request.request_id] = {
            "computed_high": 0, "output_high": 0, "recovery_target": 0,
            "counts": Counter(),
        }

    def preempt(self, request):
        call = self.calls[request.request_id]
        call["recovery_target"] = max(call["recovery_target"], request.num_computed_tokens)
        call["computed_high"] = max(call["computed_high"], request.num_computed_tokens)
        call["output_high"] = max(call["output_high"], request.num_output_tokens)
        self.totals["preemptions"] += 1
        call["counts"]["preemptions"] += 1

    def attach(self, scheduler, kv_config):
        """Wrap existing object methods, leaving the installed vLLM source intact."""
        connector = scheduler.connector
        if connector is None:
            return
        cs = connector.connector_scheduler
        self.manager = manager = cs.manager
        if len(cs.config.kv_group_configs) != 1:
            raise ValueError("Aggregate telemetry currently requires one full-attention KV group")
        self.chunk_tokens = cs.config.kv_group_configs[0].tokens_per_chunk
        group = kv_config.kv_cache_groups[0]
        self.chunk_bytes = (group.kv_cache_spec.page_size_bytes * len(group.layer_names)
                            * cs.config.blocks_per_chunk)
        prepare = manager.prepare_store

        def prepare_store(keys, req_context):
            result = prepare(keys, req_context)
            started = time.perf_counter()
            self.totals["dram_store_attempts"] += 1
            if result is None:
                self.totals["dram_store_allocation_failures"] += 1
            else:
                self.totals["dram_evicted_chunks"] += len(result.evicted_keys)
                self.totals["dram_stored_chunks_scheduled"] += len(result.keys_to_store)
            self.overhead_ms += (time.perf_counter() - started) * 1000
            return result

        manager.prepare_store = prepare_store
        alloc = connector.update_state_after_alloc

        def update_state_after_alloc(request, blocks, num_external_tokens):
            result = alloc(request, blocks, num_external_tokens)
            if request.num_computed_tokens == 0:
                self._external[request.request_id] = num_external_tokens
            return result

        connector.update_state_after_alloc = update_state_after_alloc
        record = scheduler.kv_cache_manager.record_prefix_cache_stats

        def record_prefix_cache_stats(request, num_local):
            started = time.perf_counter()
            external = self._external.pop(request.request_id, 0)
            self.admission(request, num_local, external)
            self.overhead_ms += (time.perf_counter() - started) * 1000
            return record(request, num_local)

        scheduler.kv_cache_manager.record_prefix_cache_stats = record_prefix_cache_stats
        update = connector.update_connector_output

        def update_connector_output(output):
            started = time.perf_counter()
            meta = output.kv_connector_worker_meta
            if meta is not None:
                for direction in ("load", "store"):
                    stats = getattr(meta.transfer_stats, direction)
                    self.totals[f"dram_{direction}_bytes"] += stats.bytes
                    self.totals[f"dram_{direction}_seconds"] += stats.time
                    self.totals[f"dram_{direction}_completed_jobs"] += len(stats.sizes)
            self.overhead_ms += (time.perf_counter() - started) * 1000
            return update(output)

        connector.update_connector_output = update_connector_output

    def admission(self, request, gpu, dram):
        call = self.calls[request.request_id]
        counts = call["counts"]
        resumed = request.num_preemptions > 0
        for scope in ("admission", "resume" if resumed else "initial_admission"):
            key = f"{scope}_count"
            counts[key] += 1
            self.totals[key] += 1
            for medium, start, end in (("gpu", 0, gpu), ("dram", gpu, gpu + dram)):
                for part, low, high in (("prompt", 0, request.num_prompt_tokens),
                                        ("history", request.num_prompt_tokens, request.num_tokens)):
                    key = f"{scope}_{medium}_{part}_hit_tokens"
                    value = overlap(start, end, low, high)
                    counts[key] += value
                    self.totals[key] += value

    def step(self, pending, elapsed_ms):
        started = time.perf_counter()
        size = len(pending)
        self.batch_sizes[size] += 1
        self.batch_time_ms[size] += elapsed_ms
        self.totals["steps"] += 1
        self.totals["execution_window_ms"] += elapsed_ms
        self.totals["scheduled_call_steps"] += size
        self.totals["batch_size_time_integral_ms"] += size * elapsed_ms
        progressing = 0
        for rid, (request, _, output_start, raw_start, count) in pending.items():
            call = self.calls[rid]
            end = raw_start + count
            prompt = request.num_prompt_tokens
            target = call["recovery_target"]
            values = {
                "executed_tokens": count,
                "executed_prompt_tokens": overlap(raw_start, end, 0, prompt),
                "executed_history_tokens": max(0, end - max(raw_start, prompt)),
                "recomputed_prompt_tokens": overlap(raw_start, end, 0, min(prompt, target)),
                "recomputed_history_tokens": overlap(raw_start, end, prompt, target),
                "new_output_tokens": request.num_output_tokens - output_start,
            }
            progress = end > call["computed_high"] or request.num_output_tokens > call["output_high"]
            if not progress:
                values["no_progress_call_steps"] = 1
                values["no_progress_call_window_ms"] = elapsed_ms
            else:
                progressing += 1
            for key, value in values.items():
                self.totals[key] += value
                call["counts"][key] += value
            call["computed_high"] = max(call["computed_high"], end)
            call["output_high"] = max(call["output_high"], request.num_output_tokens)
        if size and not progressing:
            self.totals["all_calls_no_progress_steps"] += 1
            self.totals["all_calls_no_progress_window_ms"] += elapsed_ms
        if not size:
            self.totals["empty_steps"] += 1
            self.totals["empty_execution_window_ms"] += elapsed_ms
        self.overhead_ms += (time.perf_counter() - started) * 1000

    def finish(self, rid):
        self._external.pop(rid, None)
        return dict(self.calls.pop(rid)["counts"])

    def flush(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_emit < self.interval:
            return
        started = time.perf_counter()
        self.last_emit = now
        occupancy = {}
        if self.manager is not None:
            m = self.manager
            resident = m._num_allocated_blocks - len(m._free_list)
            occupancy = {"resident_chunks": resident, "capacity_chunks": m._num_blocks,
                         "evictable_chunks": m._num_evictable_cache_blocks,
                         "write_pending_chunks": m._num_write_pending_blocks,
                         "chunk_bytes": self.chunk_bytes, "chunk_tokens": self.chunk_tokens}
            self.totals["dram_peak_resident_chunks_sampled"] = max(
                self.totals["dram_peak_resident_chunks_sampled"], resident)
        self.emit("telemetry", schema="aggregate-v1", monotonic=now, final=force,
                  totals=dict(self.totals), batch_sizes=dict(self.batch_sizes),
                  batch_time_ms=dict(self.batch_time_ms), dram=occupancy,
                  instrumentation_cpu_ms=self.overhead_ms,
                  active_requests=len(self.calls))
        self.overhead_ms += (time.perf_counter() - started) * 1000
