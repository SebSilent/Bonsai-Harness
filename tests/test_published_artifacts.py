import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_entries(node):
    if isinstance(node, dict):
        if set(node.keys()) >= {"path", "sha256"}:
            yield node
        for value in node.values():
            yield from _artifact_entries(value)
    elif isinstance(node, list):
        for value in node:
            yield from _artifact_entries(value)


class PublishedArtifactsTest(unittest.TestCase):
    def test_results_artifacts_exist_and_match_hashes(self):
        for name in ("artificial-context-results.json", "research-results.json"):
            results_path = ROOT / "docs" / name
            self.assertTrue(results_path.is_file(), name)
            data = json.loads(results_path.read_text(encoding="utf-8"))
            entries = list(_artifact_entries(data))
            self.assertGreaterEqual(len(entries), 6, name)
            for entry in entries:
                path = ROOT / entry["path"]
                self.assertTrue(path.is_file(), str(path))
                self.assertEqual(_sha256(path), entry["sha256"], str(path))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
