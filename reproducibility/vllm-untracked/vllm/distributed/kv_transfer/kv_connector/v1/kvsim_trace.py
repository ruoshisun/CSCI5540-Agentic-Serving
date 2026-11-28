# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional KVConnector tracing for KVSim serial experiments.

Enabled when ``KVSIM_TRACE_DIR`` is set. Each scheduler / worker process
appends JSONL events next to the unified ``KVConnectorBase_V1`` methods
so load/store stages can be joined with the client-side request log.

Also hooks LMCache / MooncakeStore / OffloadingConnector internals for
the same lookup / store prepare+d2h+commit / load prepare+h2d+cleanup
breakdown. Transfer events carry ``transferred_bytes`` (kernel traffic).
For fused GPU formats the host MemoryObj is still ``[2, L, T, D]`` but
the kernel only walks plane 0; ``counted_bytes`` keeps ``get_size()``.
Prefill GEMM is not instrumented. When tracing is on, also wraps
``Scheduler.schedule``, ``model.compute_logits``, and
``GPUModelRunner.sample_tokens`` so the post-forward remainder can be
split. ``compute_logits`` host time is kernel launch only (no extra
CUDA sync); GPU elapsed is attached later on ``sample_tokens_end`` as
``logits_cuda_ms`` if the end event has already completed.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_TRACE_DIR = os.environ.get("KVSIM_TRACE_DIR", "")
_FP = None
_ROLE = "unknown"
_BYTES_PER_TOKEN = 0
_NUM_LAYERS = 0
_BLOCK_SIZE = 0
_LMCACHE_WRAPPED = False
_MOONCAKE_WRAPPED = False
_OFFLOAD_SCHED_WRAPPED = False
_OFFLOAD_WORKER_WRAPPED = False
_STEP_STAGES_WRAPPED = False
_TLS = threading.local()
# Offloading job_id -> {req_id, direction} for async completion events.
_OFFLOAD_JOBS: dict[int, dict[str, Any]] = {}


def enabled() -> bool:
    return bool(os.environ.get("KVSIM_TRACE_DIR"))


def _fp():
    global _FP, _TRACE_DIR
    trace_dir = os.environ.get("KVSIM_TRACE_DIR", "")
    if not trace_dir:
        return None
    if _FP is not None and _TRACE_DIR == trace_dir:
        return _FP
    os.makedirs(trace_dir, exist_ok=True)
    path = os.path.join(trace_dir, f"{_ROLE}-{os.getpid()}.jsonl")
    _FP = open(path, "a", buffering=1)
    _TRACE_DIR = trace_dir
    return _FP


def kvsim_event(name: str, **fields: Any) -> None:
    """Write one JSONL event. No-op when tracing is off."""
    if not os.environ.get("KVSIM_TRACE_DIR"):
        return
    t_ns = fields.pop("t_ns", None)
    t_wall = fields.pop("t_wall", None)
    rec = {
        "event": name,
        "role": _ROLE,
        "pid": os.getpid(),
        "t_ns": t_ns if t_ns is not None else time.perf_counter_ns(),
        "t_wall": t_wall if t_wall is not None else time.time(),
    }
    rec.update(fields)
    fp = _fp()
    if fp is None:
        return
    fp.write(json.dumps(rec, default=_json_default) + "\n")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    t = type(obj)
    name = t.__name__
    if name in {"Tensor", "Size"}:
        try:
            return {"type": name, "shape": list(obj.shape), "numel": int(obj.numel())}
        except Exception:
            return name
    if hasattr(obj, "hex") and name in {"BlockHash", "bytes"}:
        try:
            return obj.hex()
        except Exception:
            pass
    return str(obj)[:256]


def _clip(seq: Any, n: int = 16) -> Any:
    if seq is None:
        return None
    try:
        lst = list(seq)
    except TypeError:
        return _json_default(seq)
    if len(lst) <= n:
        return [_json_default(x) for x in lst]
    return [_json_default(x) for x in lst[:n]] + [f"...+{len(lst) - n}"]


def _memory_objs_bytes(objs: Any) -> int:
    """Sum ``MemoryObj.get_size()`` over a (possibly nested) list."""
    return _memory_objs_info(objs)[0]


def _memory_objs_info(objs: Any) -> tuple[int, int, str | None]:
    """Return ``(nbytes, n_objs, device_type)`` for a MemoryObj tree.

    ``device_type`` is ``cpu`` / ``cuda`` / ``mixed`` when tensors are
    present. Used to tell zero-copy host H2D from a GPU-resident scatter.
    """
    return _memory_objs_diag(objs)[:3]


def _flatten_memory_objs(objs: Any) -> list[Any]:
    if objs is None:
        return []
    if isinstance(objs, (list, tuple)):
        out: list[Any] = []
        for obj in objs:
            out.extend(_flatten_memory_objs(obj))
        return out
    return [objs]


def _memory_objs_diag(objs: Any) -> tuple[int, int, str | None, dict[str, Any]]:
    """Bytes / count / device plus pin + shape for H2D/D2H forensics."""
    total = 0
    n_objs = 0
    devices: set[str] = set()
    pinned = 0
    unpinned = 0
    shapes: list[str] = []
    tensor_nbytes = 0
    for obj in _flatten_memory_objs(objs):
        getter = getattr(obj, "get_size", None)
        if callable(getter):
            try:
                total += int(getter())
            except Exception:
                pass
            n_objs += 1
        tensor = getattr(obj, "tensor", None)
        if tensor is None:
            continue
        dev = getattr(tensor, "device", None)
        if dev is not None:
            devices.add(getattr(dev, "type", str(dev)))
        try:
            if bool(getattr(tensor, "is_pinned", False)):
                pinned += 1
            else:
                unpinned += 1
        except Exception:
            unpinned += 1
        try:
            tensor_nbytes += int(tensor.nbytes)
        except Exception:
            pass
        try:
            shapes.append(str(tuple(tensor.shape)))
        except Exception:
            pass
    if not devices:
        src = None
    elif len(devices) == 1:
        src = next(iter(devices))
    else:
        src = "mixed"
    extra: dict[str, Any] = {
        "n_pinned": pinned,
        "n_unpinned": unpinned,
        "tensor_nbytes": tensor_nbytes,
    }
    if shapes:
        extra["tensor_shape"] = shapes[0]
        extra["n_tensor_shapes"] = len(set(shapes))
    return total, n_objs, src, extra


def _slot_span_stats(slot_mapping: Any, starts: Any, ends: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if slot_mapping is None or starts is None or ends is None:
        return out
    try:
        n_tok = 0
        n_neg = 0
        skip_tokens = 0
        for start, end in zip(list(starts), list(ends), strict=False):
            s, e = int(start), int(end)
            n_tok += max(0, e - s)
            sl = slot_mapping[s:e]
            n_neg += int((sl < 0).sum().item())
        out["span_tokens"] = n_tok
        out["slot_neg"] = n_neg
        out["slot_valid"] = n_tok - n_neg
    except Exception:
        return out
    return out


_FUSED_KV_MARKERS = (
    "NL_X_NB_BS_NH_CS",
    "NL_X_NB_NH_BS_CS",
    "NL_X_NB_BS_NH_TWO_HS",
    "NL_X_NB_NH_BS_TWO_HS",
)


def _is_fused_kv_format(fmt: Any) -> bool:
    text = str(fmt or "")
    return any(marker in text for marker in _FUSED_KV_MARKERS)


def _kernel_xfer_bytes(counted: int, meta: dict[str, Any]) -> int:
    """Bytes the fused/unfused kernel actually moves.

    ``get_size()`` is the full KV_2LTD MemoryObj. Fused CS/TWO_HS launches
    ``k_or_v_size=1`` and ``scalars_per_token=size(3)``, so only plane 0
    (K) crosses the bus. Skip/invalid slots drop more.
    """
    kernel = max(0, int(counted or 0))
    if kernel <= 0:
        return 0
    if _is_fused_kv_format(meta.get("engine_kv_format")):
        kernel //= 2
        meta["fused_plane_only"] = True
    span = meta.get("span_tokens")
    skip = int(meta.get("skip_prefix_tokens") or 0)
    neg = int(meta.get("slot_neg") or 0)
    if span:
        copied = max(0, int(span) - skip - neg)
        if copied != int(span) and int(span) > 0:
            kernel = int(round(kernel * copied / int(span)))
    meta["counted_bytes"] = int(counted)
    meta["kernel_bytes"] = kernel
    return kernel


def _skip_prefix_tokens(vllm_cached: Any, starts: Any, ends: Any) -> int:
    try:
        cached = int(vllm_cached or 0)
    except Exception:
        return 0
    total = 0
    if starts is None or ends is None:
        return 0
    for start, end in zip(list(starts), list(ends), strict=False):
        s, e = int(start), int(end)
        total += min(e - s, max(0, cached - s))
    return total


def _batch_sizes_bytes(sizes: Any) -> int:
    """Mooncake ``sizes`` is ``list[list[int]]`` (scatter-gather per key)."""
    if not sizes:
        return 0
    total = 0
    try:
        for item in sizes:
            if isinstance(item, (list, tuple)):
                total += sum(int(x) for x in item)
            else:
                total += int(item)
    except Exception:
        return 0
    return total


# Same thresholds as profiling/serial/probe_mooncake_memcpy.py:
# ~1–3 GB/s is TCP loopback; ~15–25 GB/s is local cudaMemcpy.
_MOONCAKE_MEMCPY_GBS = 8.0
_MOONCAKE_TCP_GBS = 4.0
_MOONCAKE_PATH_MIN_BYTES = 16 * 1024 * 1024


def _mooncake_gbs(nbytes: int, dt_ns: int) -> float | None:
    if not nbytes or not dt_ns or dt_ns <= 0:
        return None
    return (nbytes / 1e9) / (dt_ns / 1e9)


def _mooncake_xfer_path(
    nbytes: int,
    dt_ns: int,
    net_bytes: int | None = None,
) -> tuple[float | None, str]:
    """Classify one put/get as ``memcpy``, ``tcp``, ``small``, or ``ambiguous``."""
    gbs = _mooncake_gbs(nbytes, dt_ns)
    if nbytes < _MOONCAKE_PATH_MIN_BYTES:
        return gbs, "small"
    if net_bytes is not None and nbytes > 0 and net_bytes >= 0.4 * nbytes:
        return gbs, "tcp"
    # No TCP payload: data stayed in-process (memcpy). GB/s can still look
    # like loopback when a large batch is RPC-bound.
    if net_bytes is not None and nbytes > 0 and net_bytes < 0.05 * nbytes:
        return gbs, "memcpy"
    if gbs is None:
        return None, "unknown"
    if gbs >= _MOONCAKE_MEMCPY_GBS:
        return gbs, "memcpy"
    if gbs <= _MOONCAKE_TCP_GBS:
        return gbs, "tcp"
    return gbs, "ambiguous"


def _net_snapshot() -> dict[str, int]:
    """TCP segment + all-interface byte counters (memcpy should barely move)."""
    out = {"tcp_in_segs": 0, "tcp_out_segs": 0, "iface_rx": 0, "iface_tx": 0}
    try:
        lines = Path("/proc/net/snmp").read_text().splitlines()
        for i, line in enumerate(lines[:-1]):
            if not line.startswith("Tcp:"):
                continue
            keys = line.split()
            vals = lines[i + 1].split()
            if keys[0] != "Tcp:" or vals[0] != "Tcp:" or len(keys) != len(vals):
                continue
            idx_in = keys.index("InSegs") if "InSegs" in keys else -1
            idx_out = keys.index("OutSegs") if "OutSegs" in keys else -1
            if idx_in > 0:
                out["tcp_in_segs"] = int(vals[idx_in])
            if idx_out > 0:
                out["tcp_out_segs"] = int(vals[idx_out])
            break
    except Exception:
        pass
    try:
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
            parts = line.split()
            if len(parts) < 10:
                continue
            out["iface_rx"] += int(parts[1])
            out["iface_tx"] += int(parts[9])
    except Exception:
        pass
    return out


def _net_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        "tcp_in_segs_delta": after["tcp_in_segs"] - before["tcp_in_segs"],
        "tcp_out_segs_delta": after["tcp_out_segs"] - before["tcp_out_segs"],
        "net_rx_delta": after["iface_rx"] - before["iface_rx"],
        "net_tx_delta": after["iface_tx"] - before["iface_tx"],
    }


def _replicate_preferred_segment(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    cfg = None
    if len(args) > 3:
        cfg = args[3]
    if cfg is None:
        cfg = kwargs.get("config") or kwargs.get("replicate_config")
    seg = getattr(cfg, "preferred_segment", None)
    if seg:
        return str(seg)
    return None


def _tensor_len(obj: Any) -> int | None:
    if obj is None:
        return None
    if hasattr(obj, "numel"):
        try:
            return int(obj.numel())
        except Exception:
            return None
    try:
        return len(obj)
    except TypeError:
        return None


def _summarize_req_meta(req: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "req_id",
        "request_id",
        "can_save",
        "is_last_prefill",
        "is_last_chunk",
        "token_len_chunk",
        "num_prompt_tokens",
        "store_job_id",
    ):
        if hasattr(req, key):
            val = getattr(req, key)
            if val is not None:
                out[key] = val if not isinstance(val, bytes) else val.hex()
    token_ids = getattr(req, "token_ids", None)
    n_tokens = _tensor_len(token_ids)
    if n_tokens is not None:
        out["token_ids_len"] = n_tokens
    slot = getattr(req, "slot_mapping", None)
    n_slot = _tensor_len(slot)
    if n_slot is not None:
        out["slot_mapping_len"] = n_slot
    block_ids = getattr(req, "block_ids", None) or getattr(
        req, "allocated_block_ids", None
    )
    if block_ids is not None:
        groups: list[int] = []
        if isinstance(block_ids, (list, tuple)) and block_ids:
            if isinstance(block_ids[0], (list, tuple)):
                groups = [len(g) for g in block_ids]
                flat = [b for g in block_ids for b in g]
            else:
                groups = [len(block_ids)]
                flat = list(block_ids)
            out["vllm_blocks"] = sum(groups)
            out["vllm_blocks_per_group"] = groups
            out["block_ids_head"] = _clip(flat, 8)
        elif hasattr(block_ids, "__len__"):
            out["vllm_blocks"] = len(block_ids)
    hashes = getattr(req, "block_hashes", None)
    if hashes is not None:
        try:
            out["num_keys"] = len(hashes)
            out["keys_head"] = _clip(hashes, 8)
        except TypeError:
            pass
    load_spec = getattr(req, "load_spec", None)
    if load_spec is not None:
        out["load_spec"] = {
            "vllm_cached_tokens": getattr(load_spec, "vllm_cached_tokens", None),
            "lmcache_cached_tokens": getattr(
                load_spec, "lmcache_cached_tokens", None
            ),
            "kvpool_cached_tokens": getattr(load_spec, "kvpool_cached_tokens", None),
            "can_load": getattr(load_spec, "can_load", None),
            "token_len": getattr(load_spec, "token_len", None),
        }
    save_spec = getattr(req, "save_spec", None)
    if save_spec is not None:
        out["save_spec"] = {
            "skip_leading_tokens": getattr(save_spec, "skip_leading_tokens", None),
            "can_save": getattr(save_spec, "can_save", None),
        }
    return out


def _summarize_offload_jobs(jobs: Any, direction: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not jobs:
        return items
    for job_id, job in jobs.items():
        item: dict[str, Any] = {
            "job_id": job_id,
            "req_id": getattr(job, "req_id", None),
            "direction": direction,
        }
        src = getattr(job, "src_spec", None)
        dst = getattr(job, "dst_spec", None)
        for label, spec in (("src", src), ("dst", dst)):
            if spec is None:
                continue
            bids = getattr(spec, "block_ids", None)
            if bids is not None:
                try:
                    item[f"{label}_blocks"] = int(len(bids))
                except TypeError:
                    pass
        items.append(item)
    return items


def summarize_connector_metadata(meta: Any) -> dict[str, Any]:
    if meta is None:
        return {}
    reqs = getattr(meta, "requests", None)
    load_jobs = getattr(meta, "load_jobs", None)
    store_jobs = getattr(meta, "store_jobs", None)
    if not reqs and (load_jobs or store_jobs):
        load_items = _summarize_offload_jobs(load_jobs, "load")
        store_items = _summarize_offload_jobs(store_jobs, "store")
        items = load_items + store_items
        req_ids = [it.get("req_id") for it in items if it.get("req_id")]
        load_blocks = sum(int(it.get("dst_blocks") or it.get("src_blocks") or 0) for it in load_items)
        store_blocks = sum(int(it.get("src_blocks") or it.get("dst_blocks") or 0) for it in store_items)
        return {
            "n_requests": len(set(req_ids)),
            "request_ids": list(dict.fromkeys(req_ids)),
            "vllm_blocks": load_blocks + store_blocks,
            "loaded_blocks": load_blocks,
            "stored_blocks": store_blocks,
            "layers": _NUM_LAYERS or None,
            "block_size": _BLOCK_SIZE or None,
            "bytes_per_token": _BYTES_PER_TOKEN or None,
            "backend_ops": len(items),
            "requests": items,
        }
    items = [_summarize_req_meta(r) for r in (reqs or [])]
    tokens = 0
    blocks = 0
    keys = 0
    loaded = 0
    stored = 0
    for it in items:
        tokens += int(it.get("token_ids_len") or it.get("token_len_chunk") or 0)
        blocks += int(it.get("vllm_blocks") or 0)
        keys += int(it.get("num_keys") or 0)
        ls = it.get("load_spec") or {}
        if ls.get("can_load"):
            loaded += int(
                ls.get("lmcache_cached_tokens")
                or ls.get("kvpool_cached_tokens")
                or 0
            )
        ss = it.get("save_spec") or {}
        if ss.get("can_save") or it.get("can_save"):
            n = int(it.get("token_ids_len") or it.get("token_len_chunk") or 0)
            skip = int(ss.get("skip_leading_tokens") or 0)
            stored += max(n - skip, 0)
    nbytes = tokens * _BYTES_PER_TOKEN if _BYTES_PER_TOKEN else None
    return {
        "n_requests": len(items),
        "request_ids": [it.get("req_id") or it.get("request_id") for it in items],
        "tokens": tokens,
        "vllm_blocks": blocks,
        "num_keys": keys,
        "loaded_tokens": loaded,
        "stored_tokens": stored,
        "layers": _NUM_LAYERS or None,
        "block_size": _BLOCK_SIZE or None,
        "bytes_per_token": _BYTES_PER_TOKEN or None,
        "transferred_bytes_est": nbytes,
        "backend_ops": len(items),
        "requests": items,
    }


def _meta_fields(connector: Any) -> dict[str, Any]:
    meta = getattr(connector, "_connector_metadata", None)
    if meta is None:
        return {}
    return summarize_connector_metadata(meta)


def _request_id(request: Any) -> str | None:
    return getattr(request, "request_id", None)


def _wrap_method(connector: Any, name: str, kind: str) -> None:
    orig = getattr(connector, name, None)
    if orig is None or not callable(orig):
        return

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        extra: dict[str, Any] = {"op": name, "kind": kind}
        if name == "wait_for_layer_load" or name == "save_kv_layer":
            if args:
                extra["layer_name"] = args[0]
        if name == "get_num_new_matched_tokens" and args:
            req = args[0]
            extra["request_id"] = _request_id(req)
            extra["num_computed_tokens"] = args[1] if len(args) > 1 else None
            extra["prompt_tokens"] = getattr(req, "num_tokens", None)
        if name == "update_state_after_alloc" and args:
            extra["request_id"] = _request_id(args[0])
            extra["num_external_tokens"] = args[2] if len(args) > 2 else kwargs.get(
                "num_external_tokens"
            )
        if name == "request_finished" and args:
            extra["request_id"] = _request_id(args[0])
            block_ids = args[1] if len(args) > 1 else None
            if block_ids is not None:
                try:
                    extra["vllm_blocks"] = len(block_ids)
                except TypeError:
                    pass
        if name == "get_finished" and args:
            extra["finished_req_ids"] = list(args[0] or [])
        if name == "bind_connector_metadata" and args:
            extra.update(summarize_connector_metadata(args[0]))
        elif name in (
            "start_load_kv",
            "wait_for_save",
            "save_kv_layer",
            "wait_for_layer_load",
            "get_finished",
        ):
            extra.update(_meta_fields(connector))
        t0 = time.perf_counter_ns()
        kvsim_event(f"{name}_start", **extra)
        try:
            ret = orig(*args, **kwargs)
        except Exception as e:
            kvsim_event(
                f"{name}_end",
                ok=False,
                error=type(e).__name__,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            raise
        end: dict[str, Any] = {
            **extra,
            "ok": True,
            "dt_ns": time.perf_counter_ns() - t0,
        }
        if name == "get_num_new_matched_tokens":
            matched, load_async = ret
            end["matched_tokens"] = matched
            end["load_async"] = load_async
            prompt = extra.get("prompt_tokens") or 0
            local = extra.get("num_computed_tokens") or 0
            if matched is None:
                end["hit_kind"] = "pending"
            elif prompt and matched >= max(prompt - 1 - local, 0) and matched > 0:
                end["hit_kind"] = "full"
            elif matched:
                end["hit_kind"] = "partial"
            else:
                end["hit_kind"] = "miss"
        if name == "get_finished":
            sending, recving = ret
            end["finished_sending"] = list(sending or [])
            end["finished_recving"] = list(recving or [])
        if name == "request_finished":
            delay, params = ret
            end["delay_free_blocks"] = delay
            if params:
                end["kv_transfer_params_keys"] = list(params)
        if name == "build_connector_meta":
            end.update(summarize_connector_metadata(ret))
        kvsim_event(f"{name}_end", **end)
        return ret

    setattr(connector, name, wrapped)


def _init_model_dims(connector: Any) -> None:
    global _BYTES_PER_TOKEN, _NUM_LAYERS, _BLOCK_SIZE
    cfg = getattr(connector, "_vllm_config", None)
    if cfg is None:
        return
    try:
        mc = cfg.model_config
        pc = cfg.parallel_config
        layers = int(mc.get_num_layers(pc))
        kv_heads = int(mc.get_num_kv_heads(pc))
        head_size = int(mc.get_head_size())
        kv_dtype = getattr(cfg.cache_config, "cache_dtype", "auto")
        itemsize = 2
        if str(kv_dtype) in ("fp8", "fp8_e4m3", "fp8_e5m2"):
            itemsize = 1
        _NUM_LAYERS = layers
        _BLOCK_SIZE = int(getattr(cfg.cache_config, "block_size", 0) or 0)
        _BYTES_PER_TOKEN = layers * 2 * kv_heads * head_size * itemsize
    except Exception:
        return


def _stage_fields(event_name: str, stats: Any) -> dict[str, Any]:
    extra: dict[str, Any] = {"op": event_name, "kind": "lmcache"}
    ntok = getattr(stats, "num_tokens", None)
    if ntok is not None:
        extra["num_tokens"] = ntok
    rid = getattr(_TLS, "request_id", None)
    if rid:
        extra["request_id"] = rid
        extra["lookup_id"] = rid
    if event_name == "LMCache_store_d2h":
        extra["sync_style"] = "store_stream.synchronize_per_chunk"
        extra["timing"] = "host_wall_plus_stream_sync"
    elif event_name == "LMCache_load_h2d":
        extra["sync_style"] = "load_stream.synchronize_once_after_batch"
        extra["timing"] = "host_wall_plus_stream_sync"
    else:
        extra["timing"] = "host_wall"
    return extra


def _patch_profile(cls: Any, method_name: str, event_name: str) -> None:
    orig = getattr(cls, method_name)
    if getattr(orig, "_kvsim_wrapped", False):
        return

    @contextmanager
    def wrapped(self: Any, *args: Any, **kwargs: Any):
        extra = _stage_fields(event_name, self)
        t0 = time.perf_counter_ns()
        kvsim_event(f"{event_name}_start", **extra)
        err = None
        try:
            with orig(self, *args, **kwargs):
                yield
        except Exception as e:
            err = type(e).__name__
            raise
        finally:
            dt = time.perf_counter_ns() - t0
            end = {**extra, "ok": err is None, "dt_ns": dt}
            if err:
                end["error"] = err
            gpu = getattr(_TLS, "last_cuda_event_ms", None)
            if gpu is not None and event_name in (
                "LMCache_store_d2h",
                "LMCache_load_h2d",
            ):
                end["cuda_event_ms"] = gpu
                end["host_minus_cuda_ms"] = (dt / 1e6) - gpu
            meta = dict(getattr(_TLS, "last_xfer_meta", None) or {})
            nbytes = getattr(_TLS, "last_xfer_bytes", None)
            if nbytes and event_name in (
                "LMCache_store_d2h",
                "LMCache_load_h2d",
            ):
                end["transferred_bytes"] = _kernel_xfer_bytes(int(nbytes), meta)
            if meta and event_name in (
                "LMCache_store_d2h",
                "LMCache_load_h2d",
            ):
                end.update(meta)
            kvsim_event(f"{event_name}_end", **end)
            if event_name == "LMCache_load_h2d":
                _TLS.last_h2d_end_ns = time.perf_counter_ns()
            if event_name == "LMCache_load_prepare_cpu":
                _TLS.last_load_prepare_end_ns = time.perf_counter_ns()
            _TLS.last_cuda_event_ms = None
            if event_name in ("LMCache_store_d2h", "LMCache_load_h2d"):
                _TLS.last_xfer_bytes = None
                _TLS.last_xfer_meta = None

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    setattr(cls, method_name, wrapped)


def _patch_xfer_method(cls: Any, method_name: str, stream_attr: str) -> None:
    if not hasattr(cls, method_name):
        return
    orig = getattr(cls, method_name)
    if getattr(orig, "_kvsim_wrapped", False):
        return

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        stream = getattr(self, stream_attr, None)
        start_ev = end_ev = None
        try:
            import torch

            if stream is not None and torch.cuda.is_available():
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record(stream)
        except Exception:
            start_ev = end_ev = None
        if args:
            nbytes, n_objs, src_dev, extra = _memory_objs_diag(args[0])
            if nbytes:
                _TLS.last_xfer_bytes = (
                    getattr(_TLS, "last_xfer_bytes", None) or 0
                ) + nbytes
            meta = dict(getattr(_TLS, "last_xfer_meta", None) or {})
            meta["n_chunks"] = (meta.get("n_chunks") or 0) + n_objs
            if src_dev:
                prev = meta.get("src_device")
                meta["src_device"] = (
                    src_dev if prev in (None, src_dev) else "mixed"
                )
            meta.update(extra)
            skip = kwargs.get("vllm_cached_tokens")
            if skip is not None:
                meta["vllm_cached_tokens"] = skip
            starts = args[1] if len(args) > 1 else kwargs.get("starts")
            ends = args[2] if len(args) > 2 else kwargs.get("ends")
            meta.update(_slot_span_stats(kwargs.get("slot_mapping"), starts, ends))
            skipped = _skip_prefix_tokens(skip, starts, ends)
            if skipped:
                meta["skip_prefix_tokens"] = (
                    meta.get("skip_prefix_tokens") or 0
                ) + skipped
            fmt = getattr(self, "engine_kv_format", None)
            if fmt is not None:
                meta["engine_kv_format"] = str(fmt)
            _TLS.last_xfer_meta = meta
        is_load = stream_attr == "load_stream"
        submit_name = (
            "LMCache_load_submit_cpu" if is_load else "LMCache_store_submit_cpu"
        )
        sync_name = "LMCache_load_sync_cpu" if is_load else "LMCache_store_sync_cpu"
        setup_name = (
            "LMCache_load_setup_cpu" if is_load else "LMCache_store_setup_cpu"
        )
        t_orig = time.perf_counter_ns()
        _TLS.lmcache_submit_op = submit_name
        _TLS.lmcache_submit_ns = 0
        _TLS.lmcache_sync_ns = 0
        _TLS.lmcache_n_launch = 0

        orig_stream_sync = None
        orig_cuda_sync = None
        ret = None
        try:
            import torch

            orig_stream_sync = torch.cuda.Stream.synchronize
            orig_cuda_sync = torch.cuda.synchronize

            def _sync_call(fn: Any, fn_args: tuple, fn_kwargs: dict) -> Any:
                extra_sy = _stage_fields(sync_name, None)
                extra_sy["op"] = sync_name
                t_sy = time.perf_counter_ns()
                kvsim_event(f"{sync_name}_start", **extra_sy)
                err_sy = None
                try:
                    return fn(*fn_args, **fn_kwargs)
                except Exception as e:
                    err_sy = type(e).__name__
                    extra_sy["error"] = err_sy
                    raise
                finally:
                    dt_sy = time.perf_counter_ns() - t_sy
                    _TLS.lmcache_sync_ns = (
                        getattr(_TLS, "lmcache_sync_ns", 0) or 0
                    ) + dt_sy
                    kvsim_event(
                        f"{sync_name}_end",
                        ok=err_sy is None,
                        dt_ns=dt_sy,
                        **extra_sy,
                    )

            def stream_sync_wrapped(stream_self: Any, *a: Any, **k: Any) -> Any:
                return _sync_call(orig_stream_sync, (stream_self, *a), k)

            def cuda_sync_wrapped(*a: Any, **k: Any) -> Any:
                return _sync_call(orig_cuda_sync, a, k)

            torch.cuda.Stream.synchronize = stream_sync_wrapped
            torch.cuda.synchronize = cuda_sync_wrapped
            ret = orig(self, *args, **kwargs)
        finally:
            try:
                import torch

                if orig_stream_sync is not None:
                    torch.cuda.Stream.synchronize = orig_stream_sync
                if orig_cuda_sync is not None:
                    torch.cuda.synchronize = orig_cuda_sync
            except Exception:
                pass
            _TLS.lmcache_submit_op = None
            wall_ns = time.perf_counter_ns() - t_orig
            submit_ns = int(getattr(_TLS, "lmcache_submit_ns", 0) or 0)
            sync_ns = int(getattr(_TLS, "lmcache_sync_ns", 0) or 0)
            n_launch = int(getattr(_TLS, "lmcache_n_launch", 0) or 0)
            setup_ns = wall_ns - submit_ns - sync_ns
            extra_su = _stage_fields(setup_name, None)
            extra_su["op"] = setup_name
            extra_su["n_launch"] = n_launch
            extra_su["submit_ms"] = submit_ns / 1e6
            extra_su["sync_ms"] = sync_ns / 1e6
            extra_su["gpu_copy_wall_ms"] = wall_ns / 1e6
            extra_su["connector_cls"] = type(self).__name__
            extra_su["method"] = method_name
            if setup_ns > 0:
                now = time.perf_counter_ns()
                kvsim_event(
                    f"{setup_name}_start", t_ns=now - setup_ns, **extra_su
                )
                kvsim_event(
                    f"{setup_name}_end",
                    t_ns=now,
                    ok=True,
                    dt_ns=setup_ns,
                    **extra_su,
                )
            meta = dict(getattr(_TLS, "last_xfer_meta", None) or {})
            meta["n_launch"] = n_launch
            meta["orig_wall_ms"] = wall_ns / 1e6
            meta["submit_ms"] = submit_ns / 1e6
            meta["sync_ms"] = sync_ns / 1e6
            meta["setup_ms"] = max(setup_ns, 0) / 1e6
            meta["connector_cls"] = type(self).__name__
            _TLS.last_xfer_meta = meta
        # Format is often set inside the first to_gpu/from_gpu call.
        meta = dict(getattr(_TLS, "last_xfer_meta", None) or {})
        fmt = getattr(self, "engine_kv_format", None)
        if fmt is not None:
            meta["engine_kv_format"] = str(fmt)
            _TLS.last_xfer_meta = meta
        # Only peek at the default stream after a load. Store's
        # batched_from_gpu runs next to leftover prefill; do not sync it.
        if stream_attr == "load_stream":
            try:
                import torch

                t1 = time.perf_counter_ns()
                torch.cuda.current_stream().synchronize()
                meta = dict(getattr(_TLS, "last_xfer_meta", None) or {})
                meta["default_stream_after_ms"] = (time.perf_counter_ns() - t1) / 1e6
                _TLS.last_xfer_meta = meta
            except Exception:
                pass
        if start_ev is not None and end_ev is not None:
            try:
                end_ev.record(stream)
                end_ev.synchronize()
                dt = float(start_ev.elapsed_time(end_ev))
                _TLS.last_cuda_event_ms = (
                    getattr(_TLS, "last_cuda_event_ms", None) or 0.0
                ) + dt
            except Exception:
                pass
        return ret

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    setattr(cls, method_name, wrapped)


def _patch_engine_lookup_retrieve() -> None:
    from lmcache.v1.cache_engine import LMCacheEngine

    orig_lookup = LMCacheEngine.lookup
    if not getattr(orig_lookup, "_kvsim_wrapped", False):

        def lookup_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            extra: dict[str, Any] = {
                "op": "LMCache_lookup_cpu",
                "kind": "lmcache",
                "timing": "host_wall",
            }
            lid = kwargs.get("lookup_id")
            if lid:
                extra["request_id"] = lid
                extra["lookup_id"] = lid
            t0 = time.perf_counter_ns()
            kvsim_event("LMCache_lookup_cpu_start", **extra)
            err = None
            ret = None
            try:
                ret = orig_lookup(self, *args, **kwargs)
                extra["hit_tokens"] = ret
                return ret
            except Exception as e:
                err = type(e).__name__
                extra["error"] = err
                raise
            finally:
                kvsim_event(
                    "LMCache_lookup_cpu_end",
                    ok=err is None,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )

        lookup_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        LMCacheEngine.lookup = lookup_wrapped

    orig_retrieve = LMCacheEngine.retrieve
    if not getattr(orig_retrieve, "_kvsim_wrapped", False):

        def retrieve_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            _TLS.last_h2d_end_ns = None
            _TLS.last_load_prepare_end_ns = None
            rid = kwargs.get("req_id")
            if rid:
                _TLS.request_id = rid
            extra: dict[str, Any] = {
                "op": "LMCache_load_cleanup_cpu",
                "kind": "lmcache",
                "timing": "host_wall",
            }
            if rid:
                extra["request_id"] = rid
                extra["lookup_id"] = rid
            try:
                return orig_retrieve(self, *args, **kwargs)
            finally:
                now = time.perf_counter_ns()
                start = getattr(_TLS, "last_h2d_end_ns", None) or getattr(
                    _TLS, "last_load_prepare_end_ns", None
                )
                if start is not None:
                    kvsim_event(
                        "LMCache_load_cleanup_cpu_start",
                        t_ns=start,
                        **extra,
                    )
                    kvsim_event(
                        "LMCache_load_cleanup_cpu_end",
                        t_ns=now,
                        ok=True,
                        dt_ns=now - start,
                        **extra,
                    )
                _TLS.request_id = None

        retrieve_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        LMCacheEngine.retrieve = retrieve_wrapped

    orig_store = LMCacheEngine.store
    if not getattr(orig_store, "_kvsim_wrapped", False):

        def store_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            rid = kwargs.get("req_id")
            if rid:
                _TLS.request_id = rid
            try:
                return orig_store(self, *args, **kwargs)
            finally:
                _TLS.request_id = None

        store_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        LMCacheEngine.store = store_wrapped


_LMCACHE_COPY_KERNELS = (
    "multi_layer_kv_transfer",
    "multi_layer_kv_transfer_unilateral",
    "single_layer_kv_transfer",
    "single_layer_kv_transfer_sgl",
    "multi_layer_block_kv_transfer",
)


def _lmcache_submit_name_from_call(*args: Any, **kwargs: Any) -> str | None:
    named = getattr(_TLS, "lmcache_submit_op", None)
    if named:
        return named
    for a in list(args) + list(kwargs.values()):
        s = str(a)
        if "H2D" in s:
            return "LMCache_load_submit_cpu"
        if "D2H" in s:
            return "LMCache_store_submit_cpu"
    return None


def _patch_lmcache_kernel_submit() -> None:
    """CPU time of the gather/scatter kernel launch (not DMA)."""
    try:
        import lmcache.c_ops as lmc_ops
    except Exception:
        return

    def _wrap_kernel(orig_fn: Any, kernel_name: str) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            submit_name = _lmcache_submit_name_from_call(*args, **kwargs)
            if not submit_name:
                return orig_fn(*args, **kwargs)
            extra = _stage_fields(submit_name, None)
            extra["op"] = submit_name
            extra["kernel"] = kernel_name
            extra["timing"] = "host_wall"
            t0 = time.perf_counter_ns()
            kvsim_event(f"{submit_name}_start", **extra)
            err = None
            try:
                return orig_fn(*args, **kwargs)
            except Exception as e:
                err = type(e).__name__
                extra["error"] = err
                raise
            finally:
                dt = time.perf_counter_ns() - t0
                _TLS.lmcache_submit_ns = (
                    getattr(_TLS, "lmcache_submit_ns", 0) or 0
                ) + dt
                _TLS.lmcache_n_launch = (
                    getattr(_TLS, "lmcache_n_launch", 0) or 0
                ) + 1
                extra["n_launch"] = getattr(_TLS, "lmcache_n_launch", 0)
                kvsim_event(
                    f"{submit_name}_end",
                    ok=err is None,
                    dt_ns=dt,
                    **extra,
                )

        wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        return wrapped

    for name in _LMCACHE_COPY_KERNELS:
        orig = getattr(lmc_ops, name, None)
        if orig is None or getattr(orig, "_kvsim_wrapped", False):
            continue
        setattr(lmc_ops, name, _wrap_kernel(orig, name))


def _iter_lmcache_gpu_connectors() -> list[Any]:
    try:
        from lmcache.v1.gpu_connector import gpu_connectors as gmod
    except Exception:
        return []
    out: list[Any] = []
    for name in dir(gmod):
        cls = getattr(gmod, name, None)
        if not isinstance(cls, type):
            continue
        if hasattr(cls, "batched_from_gpu") or hasattr(cls, "batched_to_gpu"):
            out.append(cls)
    return out


def maybe_wrap_lmcache() -> None:
    """Hook LMCache store/load/lookup stages when tracing is on.

    GPU copy inside ``batched_from_gpu`` / ``batched_to_gpu`` is split:

    * ``*_setup_cpu``: pointer tables / Python loop (not DMA)
    * ``*_submit_cpu``: C++/CUDA kernel *launch* (``multi_layer_kv_transfer``
      or ``single_layer_kv_transfer``; one launch per chunk or per layer)
    * ``*_sync_cpu``: ``stream.synchronize`` waiting for that copy
    * ``*_d2h`` / ``*_h2d`` CUDA events: DMA elapsed
    """
    global _LMCACHE_WRAPPED
    if _LMCACHE_WRAPPED or not enabled():
        return
    try:
        from lmcache.observability import RetrieveRequestStats, StoreRequestStats
    except Exception:
        return

    _patch_profile(
        StoreRequestStats, "profile_process_tokens", "LMCache_store_prepare_cpu"
    )
    _patch_profile(StoreRequestStats, "profile_from_gpu", "LMCache_store_d2h")
    _patch_profile(StoreRequestStats, "profile_put", "LMCache_store_commit_cpu")
    _patch_profile(
        RetrieveRequestStats, "profile_process_tokens", "LMCache_load_prepare_cpu"
    )
    _patch_profile(RetrieveRequestStats, "profile_to_gpu", "LMCache_load_h2d")
    _patch_lmcache_kernel_submit()
    for cls in _iter_lmcache_gpu_connectors():
        _patch_xfer_method(cls, "batched_from_gpu", "store_stream")
        _patch_xfer_method(cls, "batched_to_gpu", "load_stream")
    try:
        _patch_engine_lookup_retrieve()
    except Exception:
        pass
    _LMCACHE_WRAPPED = True
    kvsim_event("lmcache_wrap", connector_cls="LMCacheEngine")


def _mooncake_stage_extra(event_name: str, req_meta: Any) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "op": event_name,
        "kind": "mooncake",
        "timing": "kv_thread_host_wall",
    }
    rid = getattr(req_meta, "req_id", None) if req_meta is not None else None
    if rid:
        extra["request_id"] = rid
    return extra


class _MooncakeStoreProbe:
    """Python proxy so put/get timing does not depend on mutating the C++ store."""

    def __init__(self, inner: Any):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def batch_put_from_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        ctx = getattr(_TLS, "mooncake_io", None)
        if ctx is None:
            return inner.batch_put_from_multi_buffers(*args, **kwargs)
        closer = ctx.get("close_prepare")
        if callable(closer):
            closer("batch_put")
        keys = args[0] if args else kwargs.get("keys")
        sizes = args[2] if len(args) > 2 else kwargs.get("sizes")
        nbytes = _batch_sizes_bytes(sizes)
        t0 = time.perf_counter_ns()
        extra = {
            **_mooncake_stage_extra("Mooncake_store_d2h", ctx.get("req_meta")),
            "transferred_bytes": nbytes,
            "num_keys": len(keys) if keys is not None else 0,
            "sync_style": "batch_put_from_multi_buffers",
        }
        seg = _replicate_preferred_segment(args, kwargs)
        if seg:
            extra["preferred_segment"] = seg
        kvsim_event("Mooncake_store_d2h_start", **extra)
        err = None
        net0 = _net_snapshot()
        try:
            return inner.batch_put_from_multi_buffers(*args, **kwargs)
        except Exception as e:
            err = type(e).__name__
            raise
        finally:
            dt = time.perf_counter_ns() - t0
            net = _net_delta(net0, _net_snapshot())
            net_bytes = int(net["net_rx_delta"]) + int(net["net_tx_delta"])
            gbs, path = _mooncake_xfer_path(nbytes, dt, net_bytes)
            ctx.setdefault("xfer", []).append((t0, dt, nbytes, path))
            end = {
                **extra,
                "ok": err is None,
                "dt_ns": dt,
                "gbs": None if gbs is None else round(gbs, 3),
                "xfer_path": path,
                **net,
                "net_bytes": net_bytes,
            }
            if err:
                end["error"] = err
            kvsim_event("Mooncake_store_d2h_end", **end)

    def batch_get_into_multi_buffers(self, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        ctx = getattr(_TLS, "mooncake_io", None)
        if ctx is None:
            return inner.batch_get_into_multi_buffers(*args, **kwargs)
        keys = args[0] if args else kwargs.get("keys")
        sizes = args[2] if len(args) > 2 else kwargs.get("sizes")
        nbytes = _batch_sizes_bytes(sizes)
        t0 = time.perf_counter_ns()
        extra = {
            **_mooncake_stage_extra("Mooncake_load_h2d", ctx.get("req_meta")),
            "transferred_bytes": nbytes,
            "num_keys": len(keys) if keys is not None else 0,
            "sync_style": "batch_get_into_multi_buffers",
        }
        kvsim_event("Mooncake_load_h2d_start", **extra)
        err = None
        net0 = _net_snapshot()
        try:
            return inner.batch_get_into_multi_buffers(*args, **kwargs)
        except Exception as e:
            err = type(e).__name__
            raise
        finally:
            dt = time.perf_counter_ns() - t0
            net = _net_delta(net0, _net_snapshot())
            net_bytes = int(net["net_rx_delta"]) + int(net["net_tx_delta"])
            gbs, path = _mooncake_xfer_path(nbytes, dt, net_bytes)
            ctx.setdefault("xfer", []).append((t0, dt, nbytes, path))
            end = {
                **extra,
                "ok": err is None,
                "dt_ns": dt,
                "gbs": None if gbs is None else round(gbs, 3),
                "xfer_path": path,
                **net,
                "net_bytes": net_bytes,
            }
            if err:
                end["error"] = err
            kvsim_event("Mooncake_load_h2d_end", **end)


@contextmanager
def _install_mooncake_store_probe(thread_self: Any):
    """Temporarily replace ``self.store`` with a Python proxy.

    ``MooncakeDistributedStore`` is a C++ extension; assigning wrappers onto
    the instance fails silently. The send/recv threads always go through
    ``self.store``, including ``_maybe_offload_partial_tail``.
    """
    inner = getattr(thread_self, "store", None)
    if inner is None or isinstance(inner, _MooncakeStoreProbe):
        yield
        return
    thread_self.store = _MooncakeStoreProbe(inner)
    try:
        yield
    finally:
        thread_self.store = inner


def _patch_mooncake_send_handle() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        KVCacheStoreSendingThread,
    )

    orig = KVCacheStoreSendingThread._handle_request
    if getattr(orig, "_kvsim_wrapped", False):
        return

    def wrapped(self: Any, req_meta: Any) -> Any:
        extra = _mooncake_stage_extra("Mooncake_store_prepare_cpu", req_meta)
        t_prepare = time.perf_counter_ns()
        kvsim_event("Mooncake_store_prepare_cpu_start", **extra)
        ctx: dict[str, Any] = {"req_meta": req_meta, "xfer": []}
        _TLS.mooncake_io = ctx

        def close_prepare(reason: str, err: str | None = None) -> None:
            if ctx.get("prepare_closed"):
                return
            ctx["prepare_closed"] = True
            kvsim_event(
                "Mooncake_store_prepare_cpu_end",
                ok=err is None,
                dt_ns=time.perf_counter_ns() - t_prepare,
                closed_at=reason,
                **{**extra, **({"error": err} if err else {})},
            )

        ctx["close_prepare"] = close_prepare
        event_cls = None
        orig_sync = None
        try:
            import torch

            event_cls = getattr(torch.cuda, "Event", None)
            if event_cls is not None and hasattr(event_cls, "synchronize"):
                orig_sync = event_cls.synchronize

                def sync_wrapped(event_self: Any, *a: Any, **k: Any) -> Any:
                    close_prepare("event_synchronize")
                    fence_extra = _mooncake_stage_extra(
                        "Mooncake_store_compute_fence", req_meta
                    )
                    fence_extra["timing"] = "cuda_event_synchronize"
                    t0 = time.perf_counter_ns()
                    kvsim_event("Mooncake_store_compute_fence_start", **fence_extra)
                    ferr = None
                    try:
                        return orig_sync(event_self, *a, **k)
                    except Exception as e:
                        ferr = type(e).__name__
                        raise
                    finally:
                        end = {
                            **fence_extra,
                            "ok": ferr is None,
                            "dt_ns": time.perf_counter_ns() - t0,
                        }
                        if ferr:
                            end["error"] = ferr
                        kvsim_event("Mooncake_store_compute_fence_end", **end)

                event_cls.synchronize = sync_wrapped
        except Exception:
            event_cls = None
            orig_sync = None

        err = None
        with _install_mooncake_store_probe(self):
            try:
                return orig(self, req_meta)
            except Exception as e:
                err = type(e).__name__
                raise
            finally:
                if event_cls is not None and orig_sync is not None:
                    event_cls.synchronize = orig_sync
                close_prepare("handle_return", err=err)
                now = time.perf_counter_ns()
                xfers: list[tuple] = ctx.get("xfer") or []
                commit_t0 = (xfers[-1][0] + xfers[-1][1]) if xfers else now
                commit_extra = _mooncake_stage_extra(
                    "Mooncake_store_commit_cpu", req_meta
                )
                if xfers:
                    commit_extra["transferred_bytes"] = sum(x[2] for x in xfers)
                    commit_extra["n_puts"] = len(xfers)
                    paths = [x[3] for x in xfers if len(x) > 3]
                    if paths:
                        commit_extra["xfer_path"] = (
                            "memcpy"
                            if paths.count("memcpy") == len(paths)
                            else (
                                "tcp"
                                if paths.count("tcp") == len(paths)
                                else "mixed"
                            )
                        )
                kvsim_event(
                    "Mooncake_store_commit_cpu_start", t_ns=commit_t0, **commit_extra
                )
                kvsim_event(
                    "Mooncake_store_commit_cpu_end",
                    t_ns=now,
                    ok=err is None,
                    dt_ns=max(now - commit_t0, 0),
                    **commit_extra,
                )
                _TLS.mooncake_io = None

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    KVCacheStoreSendingThread._handle_request = wrapped


def _patch_mooncake_recv_handle() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        KVCacheStoreRecvingThread,
    )

    orig = KVCacheStoreRecvingThread._handle_request
    if getattr(orig, "_kvsim_wrapped", False):
        return

    def wrapped(self: Any, req_meta: Any) -> Any:
        extra = _mooncake_stage_extra("Mooncake_load_prepare_cpu", req_meta)
        t_prepare = time.perf_counter_ns()
        kvsim_event("Mooncake_load_prepare_cpu_start", **extra)
        ctx: dict[str, Any] = {"req_meta": req_meta, "xfer": []}
        _TLS.mooncake_io = ctx
        err = None
        with _install_mooncake_store_probe(self):
            try:
                return orig(self, req_meta)
            except Exception as e:
                err = type(e).__name__
                raise
            finally:
                now = time.perf_counter_ns()
                xfers: list[tuple] = ctx.get("xfer") or []
                first_get = xfers[0][0] if xfers else now
                kvsim_event(
                    "Mooncake_load_prepare_cpu_end",
                    ok=err is None,
                    dt_ns=first_get - t_prepare,
                    **{**extra, **({"error": err} if err else {})},
                )
                cleanup_t0 = (xfers[-1][0] + xfers[-1][1]) if xfers else now
                cleanup_extra = _mooncake_stage_extra(
                    "Mooncake_load_cleanup_cpu", req_meta
                )
                if xfers:
                    cleanup_extra["transferred_bytes"] = sum(x[2] for x in xfers)
                    cleanup_extra["n_gets"] = len(xfers)
                    paths = [x[3] for x in xfers if len(x) > 3]
                    if paths:
                        cleanup_extra["xfer_path"] = (
                            "memcpy"
                            if paths.count("memcpy") == len(paths)
                            else (
                                "tcp"
                                if paths.count("tcp") == len(paths)
                                else "mixed"
                            )
                        )
                kvsim_event(
                    "Mooncake_load_cleanup_cpu_start",
                    t_ns=cleanup_t0,
                    **cleanup_extra,
                )
                kvsim_event(
                    "Mooncake_load_cleanup_cpu_end",
                    t_ns=now,
                    ok=err is None,
                    dt_ns=max(now - cleanup_t0, 0),
                    **cleanup_extra,
                )
                _TLS.mooncake_io = None

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    KVCacheStoreRecvingThread._handle_request = wrapped


def _patch_mooncake_lookup() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        MooncakeStoreWorker,
    )

    orig = MooncakeStoreWorker.lookup
    if getattr(orig, "_kvsim_wrapped", False):
        return

    def wrapped(self: Any, num_tokens: Any, block_hashes: Any) -> Any:
        extra: dict[str, Any] = {
            "op": "Mooncake_lookup_cpu",
            "kind": "mooncake",
            "timing": "host_wall",
            "prompt_tokens": num_tokens,
            "num_hashes": len(block_hashes) if block_hashes is not None else 0,
        }
        t0 = time.perf_counter_ns()
        kvsim_event("Mooncake_lookup_cpu_start", **extra)
        err = None
        try:
            ret = orig(self, num_tokens, block_hashes)
            extra["hit_tokens"] = ret
            return ret
        except Exception as e:
            err = type(e).__name__
            extra["error"] = err
            raise
        finally:
            kvsim_event(
                "Mooncake_lookup_cpu_end",
                ok=err is None,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    MooncakeStoreWorker.lookup = wrapped


def maybe_wrap_mooncake(role: str = "worker") -> None:
    """Hook Mooncake store/load/lookup stages on the KV transfer threads.

    ``start_load_kv`` / ``wait_for_save`` are no-ops; I/O runs on the send
    and recv threads. Stages match the LMCache breakdown:
    lookup / store prepare+d2h+commit / load prepare+h2d+cleanup.
    ``store_d2h`` here is ``batch_put_from_multi_buffers`` (GPU buffer →
    Mooncake), not a host memcpy.
    """
    global _MOONCAKE_WRAPPED
    if _MOONCAKE_WRAPPED or not enabled():
        return
    if role != "worker":
        return
    try:
        _patch_mooncake_lookup()
        _patch_mooncake_send_handle()
        _patch_mooncake_recv_handle()
    except Exception:
        return
    _MOONCAKE_WRAPPED = True
    kvsim_event("mooncake_wrap", connector_cls="MooncakeStoreConnector")


def _offload_stage_extra(
    event_name: str, req_id: str | None, **more: Any
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "op": event_name,
        "kind": "offload",
        "timing": more.pop("timing", "host_wall"),
    }
    if req_id:
        extra["request_id"] = req_id
    extra.update(more)
    return extra


def _patch_offload_lookup() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

    orig = OffloadingConnectorScheduler._lookup
    if getattr(orig, "_kvsim_wrapped", False):
        return

    def wrapped(self: Any, req_status: Any) -> Any:
        rid = None
        req = getattr(req_status, "req", None)
        if req is not None:
            rid = getattr(req, "request_id", None)
        extra = _offload_stage_extra("Offload_lookup_cpu", rid)
        t0 = time.perf_counter_ns()
        kvsim_event("Offload_lookup_cpu_start", **extra)
        err = None
        try:
            ret = orig(self, req_status)
            extra["hit_tokens"] = ret
            return ret
        except Exception as e:
            err = type(e).__name__
            extra["error"] = err
            raise
        finally:
            kvsim_event(
                "Offload_lookup_cpu_end",
                ok=err is None,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )

    wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    OffloadingConnectorScheduler._lookup = wrapped


def _iter_offload_jobs(metadata: Any, attr: str) -> list[tuple[int, Any]]:
    jobs = getattr(metadata, attr, None) or {}
    if not hasattr(jobs, "items"):
        return []
    return [(int(job_id), entry) for job_id, entry in jobs.items()]


def _patch_offload_worker_jobs() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )

    orig_start = OffloadingConnectorWorker.start_kv_transfers
    if not getattr(orig_start, "_kvsim_wrapped", False):

        def start_wrapped(self: Any, metadata: Any) -> Any:
            for job_id, entry in _iter_offload_jobs(metadata, "load_jobs"):
                _OFFLOAD_JOBS[job_id] = {
                    "req_id": getattr(entry, "req_id", None),
                    "direction": "load",
                }
            return orig_start(self, metadata)

        start_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        OffloadingConnectorWorker.start_kv_transfers = start_wrapped

    orig_preempt = OffloadingConnectorWorker.handle_preemptions
    if not getattr(orig_preempt, "_kvsim_wrapped", False):

        def preempt_wrapped(self: Any, metadata: Any) -> Any:
            for job_id, entry in _iter_offload_jobs(metadata, "store_jobs"):
                _OFFLOAD_JOBS[job_id] = {
                    "req_id": getattr(entry, "req_id", None),
                    "direction": "store",
                }
            extra = {"op": "handle_preemptions", "kind": "offload"}
            flush = getattr(metadata, "jobs_to_flush", None)
            if flush:
                extra["n_flush"] = len(flush)
            t0 = time.perf_counter_ns()
            kvsim_event("Offload_handle_preemptions_start", **extra)
            try:
                ret = orig_preempt(self, metadata)
            except Exception as e:
                kvsim_event(
                    "Offload_handle_preemptions_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                raise
            kvsim_event(
                "Offload_handle_preemptions_end",
                ok=True,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            return ret

        preempt_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        OffloadingConnectorWorker.handle_preemptions = preempt_wrapped

    orig_prepare = OffloadingConnectorWorker.prepare_store_kv
    if not getattr(orig_prepare, "_kvsim_wrapped", False):

        def prepare_wrapped(self: Any, metadata: Any) -> Any:
            for job_id, entry in _iter_offload_jobs(metadata, "store_jobs"):
                _OFFLOAD_JOBS[job_id] = {
                    "req_id": getattr(entry, "req_id", None),
                    "direction": "store",
                }
            return orig_prepare(self, metadata)

        prepare_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        OffloadingConnectorWorker.prepare_store_kv = prepare_wrapped


def _patch_offload_transfer() -> None:
    from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler

    orig_xfer = SingleDirectionOffloadingHandler.transfer_async
    if not getattr(orig_xfer, "_kvsim_wrapped", False):

        def xfer_wrapped(self: Any, job_id: int, src_spec: Any, dst_spec: Any) -> Any:
            info = _OFFLOAD_JOBS.get(int(job_id), {})
            rid = info.get("req_id")
            is_store = bool(getattr(self, "gpu_to_cpu", False))
            prepare_name = (
                "Offload_store_prepare_cpu" if is_store else "Offload_load_prepare_cpu"
            )
            submit_name = (
                "Offload_store_submit_cpu" if is_store else "Offload_load_submit_cpu"
            )
            extra = _offload_stage_extra(
                prepare_name,
                rid,
                job_id=int(job_id),
                timing="host_wall",
            )
            t0 = time.perf_counter_ns()
            kvsim_event(f"{prepare_name}_start", **extra)
            ended = False

            def end_prepare(err: str | None = None, closed_at: str = "return") -> None:
                nonlocal ended
                if ended:
                    return
                ended = True
                extra["closed_at"] = closed_at
                if err:
                    extra["error"] = err
                kvsim_event(
                    f"{prepare_name}_end",
                    ok=err is None,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )

            orig_swap = getattr(self, "_swap_blocks_batch", None)

            def swap_inst(*args: Any, **kwargs: Any) -> Any:
                end_prepare(closed_at="swap_blocks_batch")
                extra_s = {
                    k: v for k, v in extra.items() if k != "closed_at"
                }
                extra_s["op"] = submit_name
                extra_s["timing"] = "host_wall"
                try:
                    extra_s["n_ops"] = int(args[0].numel())
                except Exception:
                    pass
                t_s = time.perf_counter_ns()
                kvsim_event(f"{submit_name}_start", **extra_s)
                err_s = None
                try:
                    return orig_swap(*args, **kwargs)
                except Exception as e:
                    err_s = type(e).__name__
                    extra_s["error"] = err_s
                    raise
                finally:
                    kvsim_event(
                        f"{submit_name}_end",
                        ok=err_s is None,
                        dt_ns=time.perf_counter_ns() - t_s,
                        **extra_s,
                    )

            stream_cls = None
            orig_ws = None
            try:
                from vllm.platforms import current_platform

                stream_cls = getattr(current_platform, "Stream", None)
                if stream_cls is None or not hasattr(stream_cls, "wait_stream"):
                    import torch

                    stream_cls = torch.cuda.Stream
                orig_ws = stream_cls.wait_stream

                def ws_wrapped(stream_self: Any, *a: Any, **k: Any) -> Any:
                    end_prepare(closed_at="wait_stream")
                    return orig_ws(stream_self, *a, **k)

                stream_cls.wait_stream = ws_wrapped
            except Exception:
                stream_cls = None
                orig_ws = None

            err = None
            try:
                if orig_swap is not None:
                    self._swap_blocks_batch = swap_inst
                return orig_xfer(self, job_id, src_spec, dst_spec)
            except Exception as e:
                err = type(e).__name__
                raise
            finally:
                if orig_swap is not None:
                    self._swap_blocks_batch = orig_swap
                if stream_cls is not None and orig_ws is not None:
                    stream_cls.wait_stream = orig_ws
                end_prepare(err=err, closed_at="transfer_async_return")

        xfer_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        SingleDirectionOffloadingHandler.transfer_async = xfer_wrapped

    try:
        from vllm import _custom_ops as ops
    except Exception:
        ops = None
    orig_swap = getattr(ops, "swap_blocks_batch", None) if ops is not None else None
    if orig_swap is not None and not getattr(orig_swap, "_kvsim_wrapped", False):

        def swap_wrapped_ok(*args: Any, **kwargs: Any) -> Any:
            extra = {"op": "swap_blocks_batch", "kind": "offload", "timing": "host_wall"}
            try:
                extra["n_ops"] = int(args[0].numel())
            except Exception:
                pass
            t0 = time.perf_counter_ns()
            kvsim_event("Offload_swap_blocks_batch_start", **extra)
            try:
                ret = orig_swap(*args, **kwargs)
            except Exception as e:
                kvsim_event(
                    "Offload_swap_blocks_batch_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                raise
            kvsim_event(
                "Offload_swap_blocks_batch_end",
                ok=True,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            return ret

        swap_wrapped_ok._kvsim_wrapped = True  # type: ignore[attr-defined]
        ops.swap_blocks_batch = swap_wrapped_ok

    orig_done = SingleDirectionOffloadingHandler.get_finished
    if not getattr(orig_done, "_kvsim_wrapped", False):

        def done_wrapped(self: Any) -> Any:
            is_store = bool(getattr(self, "gpu_to_cpu", False))
            xfer_name = "Offload_store_d2h" if is_store else "Offload_load_h2d"
            tail_name = (
                "Offload_store_commit_cpu" if is_store else "Offload_load_cleanup_cpu"
            )
            t_host = time.perf_counter_ns()
            results = orig_done(self)
            host_dt = time.perf_counter_ns() - t_host
            now = time.perf_counter_ns()
            for result in results:
                info = _OFFLOAD_JOBS.pop(int(result.job_id), {})
                rid = info.get("req_id")
                nbytes = (
                    int(result.transfer_size)
                    if result.transfer_size is not None
                    else 0
                )
                xfer_s = result.transfer_time
                xfer_extra = _offload_stage_extra(
                    xfer_name,
                    rid,
                    job_id=int(result.job_id),
                    transferred_bytes=nbytes,
                    timing="cuda_event",
                    sync_style="offload_stream_events",
                )
                if xfer_s is not None:
                    dt_ns = int(xfer_s * 1e9)
                    xfer_extra["cuda_event_ms"] = xfer_s * 1e3
                    kvsim_event(f"{xfer_name}_start", t_ns=now - dt_ns, **xfer_extra)
                    kvsim_event(
                        f"{xfer_name}_end",
                        t_ns=now,
                        ok=bool(result.success),
                        dt_ns=dt_ns,
                        **xfer_extra,
                    )
                tail_extra = _offload_stage_extra(
                    tail_name,
                    rid,
                    job_id=int(result.job_id),
                    transferred_bytes=nbytes,
                    timing="host_wall",
                )
                kvsim_event(f"{tail_name}_start", t_ns=t_host, **tail_extra)
                kvsim_event(
                    f"{tail_name}_end",
                    t_ns=now,
                    ok=True,
                    dt_ns=host_dt,
                    **tail_extra,
                )
            return results

        done_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        SingleDirectionOffloadingHandler.get_finished = done_wrapped


def maybe_wrap_offloading(role: str = "worker") -> None:
    """Hook OffloadingConnector lookup + GPU↔CPU copy stages.

    Transfers are async CUDA-stream jobs. ``*_prepare_cpu`` is filling
    copy-descriptor pointers (ends at ``wait_stream`` if present, else
    just before ``swap_blocks_batch``). ``*_submit_cpu`` is the CPU time
    of ``swap_blocks_batch`` / ``cuMemcpyBatchAsync`` (enqueue, not DMA).
    ``store_d2h`` / ``load_h2d`` use the handler's CUDA events;
    commit/cleanup is host bookkeeping when ``get_finished`` observes
    completion.

    Scheduler and worker connectors are created in the same process in
    the serial engine, so their wrap flags must stay independent.
    """
    global _OFFLOAD_SCHED_WRAPPED, _OFFLOAD_WORKER_WRAPPED
    if not enabled():
        return
    try:
        if role == "scheduler":
            if _OFFLOAD_SCHED_WRAPPED:
                return
            _patch_offload_lookup()
            _OFFLOAD_SCHED_WRAPPED = True
        else:
            if _OFFLOAD_WORKER_WRAPPED:
                return
            _patch_offload_worker_jobs()
            _patch_offload_transfer()
            _OFFLOAD_WORKER_WRAPPED = True
    except Exception:
        return
    kvsim_event("offload_wrap", connector_cls="OffloadingConnector", role=role)


def _ids_from_scheduler_output(so: Any) -> tuple[list[str], int | None]:
    if so is None:
        return [], None
    nst = getattr(so, "num_scheduled_tokens", None)
    ids = [str(x) for x in nst.keys()] if isinstance(nst, dict) else []
    total = getattr(so, "total_num_scheduled_tokens", None)
    try:
        total_i = int(total) if total is not None else None
    except (TypeError, ValueError):
        total_i = None
    return ids, total_i


def _step_extra(op: str, kind: str, so: Any = None) -> dict[str, Any]:
    ids, ntok = _ids_from_scheduler_output(so)
    extra: dict[str, Any] = {"op": op, "kind": kind, "n_reqs": len(ids)}
    if ids:
        extra["request_ids"] = ids
        if len(ids) == 1:
            extra["request_id"] = ids[0]
    if ntok is not None:
        extra["total_num_scheduled_tokens"] = ntok
    return extra


def _read_logits_cuda_ms() -> float | None:
    """GPU elapsed for compute_logits, only if the end event already finished.

    Must not synchronize: that would change Offload vs LMCache overlap.
    """
    pending = getattr(_TLS, "logits_cuda", None) or []
    _TLS.logits_cuda = []
    if not pending:
        return None
    total = 0.0
    n = 0
    for start_ev, end_ev in pending:
        try:
            if not end_ev.query():
                continue
            total += float(start_ev.elapsed_time(end_ev))
            n += 1
        except Exception:
            continue
    return total if n else None


def _ensure_compute_logits_wrap(runner: Any) -> None:
    model = getattr(runner, "model", None)
    orig = getattr(model, "compute_logits", None) if model is not None else None
    if orig is None or getattr(orig, "_kvsim_wrapped", False):
        return

    def logits_wrapped(*args: Any, **kwargs: Any) -> Any:
        extra = _step_extra(
            "compute_logits",
            "worker",
            getattr(_TLS, "scheduler_output", None),
        )
        start_ev = end_ev = None
        try:
            import torch

            if torch.cuda.is_available():
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
        except Exception:
            start_ev = end_ev = None
        t0 = time.perf_counter_ns()
        kvsim_event("compute_logits_start", **extra)
        try:
            ret = orig(*args, **kwargs)
        except Exception as e:
            kvsim_event(
                "compute_logits_end",
                ok=False,
                error=type(e).__name__,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            raise
        if end_ev is not None:
            try:
                end_ev.record()
                buf = getattr(_TLS, "logits_cuda", None)
                if buf is None:
                    buf = []
                    _TLS.logits_cuda = buf
                buf.append((start_ev, end_ev))
            except Exception:
                pass
        kvsim_event(
            "compute_logits_end",
            ok=True,
            dt_ns=time.perf_counter_ns() - t0,
            **extra,
        )
        return ret

    logits_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
    model.compute_logits = logits_wrapped


def _sample_request_ids(runner: Any) -> list[str]:
    state = getattr(runner, "execute_model_state", None)
    if state is None:
        return []
    so = getattr(state, "scheduler_output", None)
    ids, _ = _ids_from_scheduler_output(so)
    if ids:
        return ids
    ib = getattr(state, "input_batch", None)
    req_ids = getattr(ib, "req_ids", None) if ib is not None else None
    if not req_ids:
        return []
    return [str(x) for x in req_ids]


def _wrap_gpu_runner(cls: Any) -> None:
    orig_exec = cls.execute_model
    if not getattr(orig_exec, "_kvsim_wrapped", False):

        def execute_wrapped(
            self: Any, scheduler_output: Any, *args: Any, **kwargs: Any
        ) -> Any:
            _TLS.scheduler_output = scheduler_output
            _ensure_compute_logits_wrap(self)
            try:
                return orig_exec(self, scheduler_output, *args, **kwargs)
            finally:
                if getattr(self, "execute_model_state", None) is None:
                    _TLS.scheduler_output = None
                    _TLS.logits_cuda = []

        execute_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        cls.execute_model = execute_wrapped

    orig_sample_tokens = cls.sample_tokens
    if not getattr(orig_sample_tokens, "_kvsim_wrapped", False):

        def sample_tokens_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            ids = _sample_request_ids(self)
            extra = _step_extra(
                "sample_tokens",
                "worker",
                getattr(_TLS, "scheduler_output", None),
            )
            if ids and not extra.get("request_ids"):
                extra["request_ids"] = ids
                extra["n_reqs"] = len(ids)
                if len(ids) == 1:
                    extra["request_id"] = ids[0]
            t0 = time.perf_counter_ns()
            kvsim_event("sample_tokens_start", **extra)
            try:
                ret = orig_sample_tokens(self, *args, **kwargs)
            except Exception as e:
                kvsim_event(
                    "sample_tokens_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                _TLS.logits_cuda = []
                _TLS.scheduler_output = None
                raise
            end = {
                **extra,
                "ok": True,
                "dt_ns": time.perf_counter_ns() - t0,
            }
            cuda_ms = _read_logits_cuda_ms()
            if cuda_ms is not None:
                end["logits_cuda_ms"] = cuda_ms
            kvsim_event("sample_tokens_end", **end)
            _TLS.scheduler_output = None
            return ret

        sample_tokens_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        cls.sample_tokens = sample_tokens_wrapped

    orig_sample = getattr(cls, "sample", None)
    if orig_sample is not None and not getattr(orig_sample, "_kvsim_wrapped", False):

        def sampler_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            extra = _step_extra(
                "sampler",
                "worker",
                getattr(_TLS, "scheduler_output", None),
            )
            t0 = time.perf_counter_ns()
            kvsim_event("sampler_start", **extra)
            try:
                ret = orig_sample(self, *args, **kwargs)
            except Exception as e:
                kvsim_event(
                    "sampler_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                raise
            kvsim_event(
                "sampler_end",
                ok=True,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            return ret

        sampler_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        cls.sample = sampler_wrapped

    orig_prep = getattr(cls, "prepare_inputs", None)
    if orig_prep is not None and not getattr(orig_prep, "_kvsim_wrapped", False):

        def prepare_inputs_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            extra = _step_extra(
                "prepare_inputs",
                "worker",
                getattr(_TLS, "scheduler_output", None),
            )
            t0 = time.perf_counter_ns()
            kvsim_event("prepare_inputs_start", **extra)
            try:
                ret = orig_prep(self, *args, **kwargs)
            except Exception as e:
                kvsim_event(
                    "prepare_inputs_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                raise
            kvsim_event(
                "prepare_inputs_end",
                ok=True,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            return ret

        prepare_inputs_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        cls.prepare_inputs = prepare_inputs_wrapped


def maybe_wrap_step_stages() -> None:
    """Wrap schedule / compute_logits / sample_tokens once per process."""
    global _STEP_STAGES_WRAPPED
    if _STEP_STAGES_WRAPPED or not enabled():
        return
    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except ImportError:
        return

    orig_sched = Scheduler.schedule
    if not getattr(orig_sched, "_kvsim_wrapped", False):

        def schedule_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            extra = {"op": "schedule", "kind": "scheduler"}
            t0 = time.perf_counter_ns()
            kvsim_event("schedule_start", **extra)
            try:
                ret = orig_sched(self, *args, **kwargs)
            except Exception as e:
                kvsim_event(
                    "schedule_end",
                    ok=False,
                    error=type(e).__name__,
                    dt_ns=time.perf_counter_ns() - t0,
                    **extra,
                )
                raise
            extra = _step_extra("schedule", "scheduler", ret)
            kvsim_event(
                "schedule_end",
                ok=True,
                dt_ns=time.perf_counter_ns() - t0,
                **extra,
            )
            return ret

        schedule_wrapped._kvsim_wrapped = True  # type: ignore[attr-defined]
        Scheduler.schedule = schedule_wrapped

    runners: list[Any] = []
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as V1Runner

        runners.append(V1Runner)
    except ImportError:
        pass
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as V2Runner

        runners.append(V2Runner)
    except ImportError:
        pass
    for cls in runners:
        _wrap_gpu_runner(cls)

    _STEP_STAGES_WRAPPED = True
    kvsim_event("step_stage_wrap")


def maybe_wrap_connector(connector: Any, role: Any) -> Any:
    """Patch connector methods in-place when ``KVSIM_TRACE_DIR`` is set."""
    global _ROLE
    if not enabled():
        return connector
    role_name = getattr(role, "name", str(role)).lower()
    _ROLE = "scheduler" if "sched" in role_name else "worker"
    _init_model_dims(connector)
    maybe_wrap_step_stages()
    maybe_wrap_lmcache()
    maybe_wrap_mooncake(_ROLE)
    maybe_wrap_offloading(_ROLE)
    kvsim_event(
        "connector_wrap",
        connector_cls=type(connector).__name__,
        bytes_per_token=_BYTES_PER_TOKEN,
        layers=_NUM_LAYERS,
        block_size=_BLOCK_SIZE,
    )
    for name in (
        "get_num_new_matched_tokens",
        "update_state_after_alloc",
        "request_finished",
        "build_connector_meta",
        "start_load_kv",
        "wait_for_layer_load",
        "save_kv_layer",
        "wait_for_save",
        "get_finished",
        "bind_connector_metadata",
    ):
        kind = (
            "scheduler"
            if name
            in (
                "get_num_new_matched_tokens",
                "update_state_after_alloc",
                "request_finished",
                "build_connector_meta",
            )
            else "worker"
        )
        _wrap_method(connector, name, kind)
    return connector
