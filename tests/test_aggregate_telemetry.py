"""Token-position accounting and admission/transfer hooks without model work."""

from collections import Counter
from types import SimpleNamespace as NS
import importlib.util
import unittest

from agentic_serving.telemetry import AggregateTelemetry


class TelemetryTests(unittest.TestCase):
    def request(self):
        return NS(request_id="a", num_prompt_tokens=100, num_tokens=140,
                  num_computed_tokens=130, num_output_tokens=40, num_preemptions=0)

    def test_recovery_splits_original_prompt_and_history_and_counts_repeated_recovery(self):
        t = AggregateTelemetry(lambda *a, **k: None)
        r = self.request()
        t.add(r)
        t.preempt(r)
        t.step({"a": (r, 0, 40, 80, 50)}, 10)
        self.assertEqual(t.totals["recomputed_prompt_tokens"], 20)
        self.assertEqual(t.totals["recomputed_history_tokens"], 30)
        self.assertEqual(t.totals["all_calls_no_progress_window_ms"], 10)
        t.step({"a": (r, 100, 40, 130, 1)}, 5)
        self.assertEqual(t.totals["recomputed_history_tokens"], 30)
        self.assertEqual(t.totals["all_calls_no_progress_window_ms"], 10)
        r.num_computed_tokens = 131
        t.preempt(r)
        t.step({"a": (r, 0, 40, 100, 31)}, 7)
        self.assertEqual(t.totals["recomputed_history_tokens"], 61)

    def test_initial_history_computation_is_not_recomputation(self):
        t = AggregateTelemetry(lambda *a, **k: None)
        r = self.request()
        t.add(r)
        t.step({"a": (r, 100, 39, 129, 1)}, 10)
        self.assertEqual(t.totals["recomputed_history_tokens"], 0)
        self.assertEqual(t.totals["executed_history_tokens"], 1)

    def test_admitted_cache_segments_are_disjoint_and_resume_is_separate(self):
        t = AggregateTelemetry(lambda *a, **k: None)
        r = self.request()
        t.add(r)
        r.num_preemptions = 1
        t.admission(r, 90, 40)
        self.assertEqual(t.totals["resume_gpu_prompt_hit_tokens"], 90)
        self.assertEqual(t.totals["resume_dram_prompt_hit_tokens"], 10)
        self.assertEqual(t.totals["resume_dram_history_hit_tokens"], 30)
        self.assertEqual(t.totals["initial_admission_count"], 0)

    def test_full_batch_no_progress_is_counted_once_per_window(self):
        t = AggregateTelemetry(lambda *a, **k: None)
        a, b = self.request(), self.request()
        b.request_id = "b"
        for r in (a, b):
            t.add(r)
            t.preempt(r)
        t.step({r.request_id: (r, 0, 40, 0, 100) for r in (a, b)}, 10)
        self.assertEqual(t.totals["all_calls_no_progress_window_ms"], 10)
        self.assertEqual(t.totals["no_progress_call_window_ms"], 20)
        self.assertEqual(t.batch_sizes[2], 1)

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "Requires local vLLM")
    def test_native_cpu_manager_evictions_and_worker_completion_stats(self):
        from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
        from vllm.v1.kv_offload.base import ReqContext
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata

        t = AggregateTelemetry(lambda *a, **k: None)
        manager = CPUOffloadingManager(num_blocks=2)
        connector = NS(connector_scheduler=NS(manager=manager, config=NS(
            kv_group_configs=[NS(tokens_per_chunk=16)], blocks_per_chunk=1)),
            update_state_after_alloc=lambda *a: None,
            update_connector_output=lambda *a: None)
        scheduler = NS(connector=connector, kv_cache_manager=NS(record_prefix_cache_stats=lambda *a: None))
        config = NS(kv_cache_groups=[NS(kv_cache_spec=NS(page_size_bytes=64), layer_names=["layer"])])
        t.attach(scheduler, config)
        context = ReqContext("a")
        manager.prepare_store([b"one", b"two"], context)
        manager.complete_store([b"one", b"two"], context)
        result = manager.prepare_store([b"three"], context)
        self.assertEqual(result.evicted_keys, [b"one"])
        self.assertEqual(t.totals["dram_evicted_chunks"], 1)
        # The hook reads native completion reports without synchronizing CUDA.
        meta = OffloadingWorkerMetadata()
        meta.transfer_stats.load.record(512, 0.002)
        meta.transfer_stats.store.record(1024, 0.003)
        connector.update_connector_output(NS(kv_connector_worker_meta=meta))
        self.assertEqual(t.totals["dram_load_bytes"], 512)
        self.assertEqual(t.totals["dram_store_bytes"], 1024)
        self.assertEqual(t.totals["dram_load_seconds"], .002)
        self.assertEqual(t.totals["dram_store_completed_jobs"], 1)


if __name__ == "__main__":
    unittest.main()
