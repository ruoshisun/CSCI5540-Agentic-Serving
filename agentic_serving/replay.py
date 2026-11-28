"""Closed-loop token-ID replay with session metadata for experiment schedulers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from pathlib import Path


def metadata(run_id: str, digest: str, sid: str, round_idx: int,
             isolated: bool) -> dict:
    return {"as_run_id": run_id, "as_workload_sha256": digest,
            "as_session_id": sid, "as_round_idx": round_idx,
            "as_isolated": int(isolated)}


def completion_payload(model: str, prompt: list[int], output_len: int,
                       args: dict, seed: int) -> dict:
    return {
        "model": model, "prompt": prompt, "max_tokens": output_len,
        "temperature": 0, "seed": seed, "ignore_eos": True,
        "return_token_ids": True, "stream": True,
        "stream_options": {"include_usage": True}, "vllm_xargs": args,
    }


async def generate(client, base_url: str, payload: dict, stream_stats=None) -> tuple:
    start = time.perf_counter()
    first_ms = None
    ids: list[int] = []
    usage = None
    finish_reason = None
    done = False
    async with client.stream("POST", base_url.rstrip("/") + "/completions",
                             json=payload) as response:
        if response.status_code != 200:
            body = await response.aread()
            raise RuntimeError(f"HTTP {response.status_code}: {body[:1000]!r}")
        async for raw in sse_data(response):
            if raw == "[DONE]":
                done = True
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                if stream_stats is not None:
                    stream_stats["unicode_separators"] = (
                        stream_stats.get("unicode_separators", 0)
                        + sum((choice.get("text") or "").count(c)
                              for c in "\x85\u2028\u2029")
                    )
                tokens = choice.get("token_ids") or []
                if tokens and first_ms is None:
                    first_ms = (time.perf_counter() - start) * 1000
                ids.extend(tokens)
                finish_reason = choice.get("finish_reason") or finish_reason
    if not done:
        raise RuntimeError("Completion stream ended without [DONE]")
    if len(ids) != payload["max_tokens"]:
        raise RuntimeError(f"Expected {payload['max_tokens']} output IDs, got {len(ids)}")
    if usage is None or usage["completion_tokens"] != len(ids):
        raise RuntimeError("Missing/inconsistent server usage")
    if usage["prompt_tokens"] != len(payload["prompt"]):
        raise RuntimeError("Server prompt length differs from workload")
    return ids, usage, first_ms, (time.perf_counter() - start) * 1000, finish_reason


async def sse_data(response):
    """Frame SSE using ASCII CR/LF, preserving Unicode inside JSON strings.

    httpx.aiter_lines uses str.splitlines, which also splits valid JSON string
    contents at U+0085/U+2028/U+2029. Frame bytes before decoding UTF-8 instead.
    """
    buffer = bytearray()
    data = []
    async for chunk in response.aiter_bytes():
        buffer.extend(chunk)
        start = index = 0
        while index < len(buffer):
            char = buffer[index]
            if char not in (10, 13):
                index += 1
                continue
            if char == 13 and index + 1 == len(buffer):
                break  # CRLF may straddle chunks.
            line = bytes(buffer[start:index])
            index += 1
            if char == 13 and buffer[index:index + 1] == b"\n":
                index += 1
            start = index
            if not line:
                if data:
                    yield b"\n".join(data).decode("utf-8")
                    data.clear()
            elif line == b"data" or line.startswith(b"data:"):
                value = line[5:] if line.startswith(b"data:") else b""
                data.append(value[1:] if value.startswith(b" ") else value)
        del buffer[:start]
    # A final CR is a complete line ending; unframed/truncated events are errors.
    if buffer == b"\r" and data:
        yield b"\n".join(data).decode("utf-8")
    elif buffer or data:
        raise RuntimeError("Truncated SSE event at end of stream")


async def replay(args, sessions, digest: str):
    import httpx
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    special = set(tokenizer.all_special_ids)
    vocabulary = sorted(set(tokenizer.get_vocab().values()) - special)
    if not vocabulary:
        raise ValueError("Tokenizer has no non-special token IDs")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    epoch = time.time()
    lock = asyncio.Lock()
    with args.log.open("x") as log:
        async with httpx.AsyncClient(timeout=args.timeout, trust_env=False,
                                    limits=httpx.Limits(max_connections=256)) as client:
            async def run_session(session):
                sid = session.source_session_id
                seed = int.from_bytes(hashlib.sha256(
                    f"{args.seed}:{sid}".encode()
                ).digest()[:8], "big")
                rng = random.Random(seed)
                context: list[int] = []
                arrival = session.rounds[0].arrival_time_ms
                if not args.isolated:
                    await asyncio.sleep(max(0, arrival / 1000 - (
                        time.perf_counter() - start
                    )))
                for row in session.rounds:
                    if len(context) > row.prefix_len:
                        del context[row.prefix_len:]
                    context.extend(rng.choices(vocabulary, k=max(
                        0, row.prefix_len - len(context)
                    )))
                    context.extend(rng.choices(vocabulary, k=row.input_len))
                    prompt_len = len(context)
                    prompt_hash = hashlib.sha256(
                        b"".join(t.to_bytes(4, "little") for t in context)
                    ).hexdigest()
                    body = completion_payload(args.model, context, row.output_len,
                                              metadata(args.run_id, digest, sid,
                                                       row.round_idx, args.isolated),
                                              args.seed)
                    submit = time.time()
                    stream_stats = {}
                    try:
                        ids, usage, first, duration, reason = await generate(
                            client, args.base_url, body, stream_stats
                        )
                    except Exception as exc:
                        async with lock:
                            log.write(json.dumps({"session_id": sid,
                                "round_idx": row.round_idx, "status": "FAILED",
                                "error": str(exc)}) + "\n")
                            log.flush()
                        raise
                    cached = (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens", 0
                    )
                    record = {
                        "session_id": sid, "round_idx": row.round_idx,
                        "request_id": f"{args.run_id}:{sid}:{row.round_idx}",
                        "run_id": args.run_id, "status": "SUCCESS",
                        "arrival_time_ms": arrival, "replay_start_timestamp": epoch,
                        "submit_timestamp": submit, "post_timestamp": submit,
                        "complete_timestamp": time.time(), "first_token_ms": first,
                        "total_duration_ms": duration, "prefix_len": row.prefix_len,
                        "input_len": row.input_len, "prompt_len": prompt_len,
                        "output_len_target": row.output_len,
                        "output_len_actual": len(ids), "finish_reason": reason,
                        "trace_tool_wait_after_ms": row.tool_wait_after_ms,
                        "tool_wait_after_ms": row.tool_wait_after_ms * args.wait_scale,
                        "isolated": args.isolated, "wait_scale": args.wait_scale,
                        "server_prompt_tokens": usage["prompt_tokens"],
                        "server_completion_tokens": usage["completion_tokens"],
                        "server_cached_prompt_tokens": cached,
                        "server_prefix_hit_rate": cached / prompt_len,
                        "stream_unicode_separators": stream_stats.get(
                            "unicode_separators", 0
                        ),
                        "prompt_sha256": prompt_hash,
                        "output_sha256": hashlib.sha256(b"".join(
                            t.to_bytes(4, "little") for t in ids
                        )).hexdigest(),
                    }
                    async with lock:
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                    context.extend(ids)
                    await asyncio.sleep(row.tool_wait_after_ms / 1000 * args.wait_scale)

            if args.isolated:
                for session in sessions:
                    await run_session(session)
            else:
                # Gather's exception alone does not cancel sibling sessions.
                async with asyncio.TaskGroup() as group:
                    for session in sessions:
                        group.create_task(run_session(session))
