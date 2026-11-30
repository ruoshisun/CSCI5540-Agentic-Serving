"""Archive integrity and offline restoration, with no model/GPU dependencies."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from archive_results import export_readable, restore, store_file, verify


class ArchiveTests(unittest.TestCase):
    def test_identical_content_is_deduplicated_and_restored_with_checksums(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bundle = root / "bundle"
            a, b = root / "a.jsonl", root / "b.jsonl"
            a.write_bytes(b'{"value": 1}\n')
            b.write_bytes(a.read_bytes())
            x, y = store_file(a, bundle), store_file(b, bundle)
            self.assertEqual(x["sha256"], y["sha256"])
            self.assertEqual(len(list((bundle / "objects").glob("*.gz"))), 1)
            index = {"files": {"results/a.jsonl": x, "results/b.jsonl": y}}
            self.assertEqual(verify(bundle, index), 1)
            self.assertEqual(restore(bundle, index, root / "restored"), 2)
            self.assertEqual((root / "restored/results/a.jsonl").read_bytes(), a.read_bytes())
            with self.assertRaises(FileExistsError):
                restore(bundle, index, root / "restored")

    def test_live_jsonl_incomplete_tail_is_not_archived(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "live.jsonl"
            source.write_bytes(b'{"ok":1}\n{"partial":')
            entry = store_file(source, root / "bundle")
            self.assertEqual(entry["bytes"], 9)
            self.assertGreater(entry["trimmed_incomplete_tail_bytes"], 0)
            with gzip.open(root / "bundle/objects" / (entry["sha256"] + ".gz"), "rb") as stream:
                self.assertEqual(json.loads(stream.read()), {"ok": 1})

    def test_restore_rejects_path_escape_before_writing(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaisesRegex(ValueError, "Unsafe archive path"):
                restore(root, {"files": {"../outside": {}}}, root / "restored")
            self.assertFalse((root / "outside").exists())

    def test_completed_comparisons_have_readable_exports_without_frozen_code(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            bundle = root / "bundle"
            source = root / "summary.json"
            source.write_text('{"state": "complete"}\n')
            entry = store_file(source, bundle)
            names = {
                "results/offload-all-gpu0-20261129-02/comparison.json": "prompt-and-decode/comparison.json",
                "results/offload-all-gpu0-20261129-02/plas/telemetry-summary.json": "prompt-and-decode/plas/telemetry-summary.json",
                "results/dram-sweep-gpu0-10s-20261129-01/sweep-comparison.json": "dram-sweep/sweep-comparison.json",
                "results/dram-sweep-gpu0-10s-20261129-01/dram_128g_mlfq/metrics.json": "dram-sweep/dram_128g_mlfq/metrics.json",
            }
            index = {"files": dict.fromkeys(names, entry)}
            index["files"]["results/dram-sweep-gpu0-10s-20261129-01/code/metrics.json"] = entry
            export_readable(root, bundle, index)
            for relative in names.values():
                self.assertEqual((bundle / "readable" / relative).read_bytes(), source.read_bytes())
            self.assertFalse((bundle / "readable/dram-sweep/code").exists())


if __name__ == "__main__":
    unittest.main()
