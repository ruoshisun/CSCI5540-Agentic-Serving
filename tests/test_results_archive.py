"""Archive integrity and offline restoration, with no model/GPU dependencies."""

import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from archive_results import restore, store_file, verify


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


if __name__ == "__main__":
    unittest.main()
