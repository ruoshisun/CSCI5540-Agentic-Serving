#!/usr/bin/env python3
"""Export/verify/restore deduplicated result snapshots using only the stdlib.

Open files once, capture their current prefix, and keep complete JSONL records.
Active experiments are never paused or signalled; their snapshot is not atomic
across files and is explicitly marked partial. No GPU or network access.
"""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"uv-cache", "runtime-cache", "__pycache__", ".git"}
LEGACY = ("fcfs_replay_dry_run.md", "tracelab_workload_analysis.md",
          "scheduling_implementation.md", "offload_experiments.md", "dram_capacity_experiments.md")


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def store_file(path, bundle):
    """Stable inode + bounded prefix; append-only files may grow after capture."""
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        size = stat.st_size
        if path.suffix in {".jsonl", ".log"} and size:
            # A record can exceed 64 KiB; search backward until a newline exists.
            start = max(0, size - 65536)
            while True:
                stream.seek(start)
                tail = stream.read(size - start)
                found = tail.rfind(b"\n")
                if found >= 0 or start == 0:
                    size = start + found + 1 if found >= 0 else 0
                    break
                start = max(0, start - 65536)
        stream.seek(0)
        digest = hashlib.sha256()
        remaining = size
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise RuntimeError(f"File truncated during snapshot: {path}")
            digest.update(block)
            remaining -= len(block)
        sha = digest.hexdigest()
        blob = bundle / "objects" / (sha + ".gz")
        if not blob.exists():
            stream.seek(0)
            blob.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=blob.parent, delete=False) as temporary:
                temp_path = Path(temporary.name)
                with gzip.GzipFile(filename="", fileobj=temporary, mode="wb", compresslevel=3, mtime=0) as compressed:
                    remaining = size
                    second = hashlib.sha256()
                    while remaining:
                        block = stream.read(min(1024 * 1024, remaining))
                        if not block:
                            raise RuntimeError(f"File truncated during compression: {path}")
                        compressed.write(block)
                        second.update(block)
                        remaining -= len(block)
            if second.hexdigest() != sha:
                temp_path.unlink()
                raise RuntimeError(f"Captured prefix changed during compression: {path}")
            if temp_path.stat().st_size >= 100 * 2**20:
                temp_path.unlink()
                raise ValueError(f"Compressed object exceeds GitHub's 100 MiB limit: {path}")
            temp_path.replace(blob)
        return {"sha256": sha, "bytes": size, "source_bytes_at_open": stat.st_size,
                "compressed_bytes": blob.stat().st_size, "mtime_ns": stat.st_mtime_ns,
                "trimmed_incomplete_tail_bytes": stat.st_size - size}


def export(root, bundle):
    started = utc()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = bundle / "snapshots" / stamp
    snapshot.mkdir(parents=True, exist_ok=False)
    index = {"schema": "results-archive-v1", "started_at": started, "files": {},
             "runs": {}, "exclusions": sorted(EXCLUDED) + ["GPU lock", "model weights", "upstream DuckDB", "Python environment binaries"],
             "consistency": "Closed files are preserved exactly. Active logs are bounded complete-line prefixes; files are captured at different times, not a coordinated run checkpoint."}
    paths = []
    for path in sorted((root / "results").rglob("*")):
        relative = path.relative_to(root)
        if (not path.is_file() or path.is_symlink() or EXCLUDED.intersection(relative.parts)
                or path.name == "gpu0-experiment.lock"):
            continue
        paths.append(path)
    paths += [root / name for name in LEGACY if (root / name).exists()]
    for i, path in enumerate(paths):
        relative = str(path.relative_to(root))
        index["files"][relative] = store_file(path, bundle)
        if i % 200 == 0:
            print(f"Archived {i}/{len(paths)} files", flush=True)
    # Read run status from the archived bytes, so labels match this snapshot.
    for name, entry in index["files"].items():
        p = Path(name)
        if p.name == "status.json" and len(p.parts) == 3:
            with gzip.open(bundle / "objects" / (entry["sha256"] + ".gz"), "rt") as stream:
                status = json.load(stream)
            index["runs"][p.parent.name] = status
    objects = {v["sha256"]: v for v in index["files"].values()}
    index["finished_at"] = utc()
    index["statistics"] = {
        "files": len(index["files"]), "unique_objects": len(objects),
        "source_bytes_including_duplicates": sum(v["bytes"] for v in index["files"].values()),
        "unique_uncompressed_bytes": sum(v["bytes"] for v in objects.values()),
        "unique_compressed_bytes": sum(v["compressed_bytes"] for v in objects.values()),
        "largest_compressed_object_bytes": max((v["compressed_bytes"] for v in objects.values()), default=0),
    }
    dump(snapshot / "index.json", index)
    dump(bundle / "latest.json", {"index": str((snapshot / "index.json").relative_to(bundle)),
                                   "finished_at": index["finished_at"], "statistics": index["statistics"]})
    export_readable(root, bundle, index)
    return index


def export_readable(root, bundle, index):
    """Convenient direct views; archive objects are the authoritative snapshot."""
    base = "results/overnight-gpu0-20261127-09/"
    full_offload = "results/offload-all-gpu0-20261129-02/"
    sweep = "results/dram-sweep-gpu0-10s-20261129-01/"
    for name, entry in index["files"].items():
        dest = None
        if name.startswith(base) and Path(name).name in {
                "metrics.json", "sessions.csv", "requests.csv", "comparison.csv", "comparison.json",
                "run-config.json", "status.json", "scheduler.json", "resume.json", "validation-override.json"}:
            if "/code/" not in name:
                dest = bundle / "readable/prompt-only" / name[len(base):]
        elif name.startswith("results/scheduler-analysis-20261129/"):
            dest = bundle / "readable/analysis" / name.split("scheduler-analysis-20261129/", 1)[1]
        elif name.startswith(full_offload) and "/code/" not in name and Path(name).name in {
                "status.json", "run-config.json", "offload-validation.json", "telemetry-microbenchmark.json",
                "telemetry-summary.json", "metrics.json", "sessions.csv", "requests.csv", "call-costs.csv",
                "comparison.csv", "comparison.json", "ablation.json", "scheduler.json", "source-hashes.json"}:
            dest = bundle / "readable/prompt-and-decode" / name[len(full_offload):]
        elif name.startswith(sweep) and "/code/" not in name and Path(name).name in {
                "status.json", "run-config.json", "scheduler.json", "source-hashes.json", "sweep-plan.json",
                "sweep-comparison.csv", "sweep-comparison.json", "telemetry-summary.json", "metrics.json",
                "sessions.csv", "requests.csv", "call-costs.csv", "workload.validation.json"}:
            dest = bundle / "readable/dram-sweep" / name[len(sweep):]
        if dest:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(bundle / "objects" / (entry["sha256"] + ".gz"), "rb") as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)


def read_index(bundle, snapshot=None):
    path = bundle / (snapshot or json.loads((bundle / "latest.json").read_text())["index"])
    return json.loads(path.read_text())


def verify(bundle, index):
    entries = {v["sha256"]: v for v in index["files"].values()}
    for sha, entry in entries.items():
        digest = hashlib.sha256()
        size = 0
        with gzip.open(bundle / "objects" / (sha + ".gz"), "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        if digest.hexdigest() != sha or size != entry["bytes"]:
            raise ValueError(f"Archive checksum mismatch: {sha}")
    return len(entries)


def restore(bundle, index, destination, prefix=""):
    destination = destination.resolve()
    selected = {name: entry for name, entry in index["files"].items() if name.startswith(prefix)}
    if not selected:
        raise ValueError("No archived paths match the prefix")
    for name in selected:
        target = (destination / name).resolve()
        if not target.is_relative_to(destination) or target == destination:
            raise ValueError(f"Unsafe archive path: {name}")
        if target.exists():
            raise FileExistsError(f"Restore only into a fresh directory: {target}")
    for name, entry in selected.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(bundle / "objects" / (entry["sha256"] + ".gz"), "rb") as source, target.open("xb") as output:
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: source.read(1024 * 1024), b""):
                output.write(block)
                digest.update(block)
                size += len(block)
        if digest.hexdigest() != entry["sha256"] or size != entry["bytes"]:
            target.unlink()
            raise ValueError(f"Restore checksum mismatch: {name}")
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify", "restore"))
    parser.add_argument("--bundle", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--snapshot", help="Snapshot index path relative to bundle")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    if args.action == "export":
        result = export(ROOT, args.bundle)
        print(json.dumps(result["statistics"], indent=2))
    elif args.action == "verify":
        print("Verified unique objects:", verify(args.bundle, read_index(args.bundle, args.snapshot)))
    else:
        if not args.destination:
            parser.error("restore requires --destination")
        print("Restored files:", restore(args.bundle, read_index(args.bundle, args.snapshot), args.destination, args.prefix))


if __name__ == "__main__":
    main()
