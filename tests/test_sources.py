import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from verify_sources import audit_sources


class SourceAuditTests(unittest.TestCase):
    def fixture(self, root):
        (root / "third_party").mkdir()
        vendor = root / "third_party" / "source.py"
        vendor.write_bytes(b"source\n")
        digest = hashlib.sha256(vendor.read_bytes()).hexdigest()
        (root / "upstream_sources.json").write_text(json.dumps({
            "sources": [{"vendored_path": "third_party/source.py", "sha256": digest}]}))
        (root / "local.py").write_bytes(b"local\n")
        (root / "reuse_manifest.json").write_text(json.dumps({"files": [{
            "path": "local.py", "sha256": hashlib.sha256(b"old local\n").hexdigest()}]}))
        return vendor

    def test_local_modifications_are_reported_not_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            report = audit_sources(root)
            self.assertTrue(report["ok"])
            self.assertEqual(report["reuse"][0]["status"], "modified")
            self.assertEqual(report["upstream"][0]["status"], "matched")

    def test_changed_or_missing_upstream_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vendor = self.fixture(root)
            vendor.write_bytes(b"changed\n")
            self.assertFalse(audit_sources(root)["ok"])
            vendor.unlink()
            self.assertEqual(audit_sources(root)["upstream"][0]["status"], "missing")

    def test_manifest_cannot_escape_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            (root / "upstream_sources.json").write_text(json.dumps({
                "sources": [{"vendored_path": "../outside.py", "sha256": "a" * 64}]}))
            with self.assertRaises(ValueError):
                audit_sources(root)

    def test_distributed_upstream_snapshot_matches(self):
        report = audit_sources(Path(__file__).resolve().parents[1])
        self.assertTrue(report["ok"], report)
        self.assertGreaterEqual(len(report["upstream"]), 14)


if __name__ == "__main__":
    unittest.main()
