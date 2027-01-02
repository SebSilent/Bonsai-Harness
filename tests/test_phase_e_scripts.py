import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PhaseEScriptsTest(unittest.TestCase):
    def test_disk_side_defaults(self):
        mod = _load("disk_side_multihop", "scripts/disk_side_multihop.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270113)
        self.assertEqual(mod.ARMS, ("disk_resolved", "in_context_cot"))
        self.assertEqual(mod.BUDGET, 1024)

    def test_self_structuring_promotes_high_signal_lines(self):
        mod = _load("self_structuring_state", "scripts/self_structuring_state.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270114)
        text = "[EP:7] record this: the pin for Lumen is 42"
        self.assertTrue(mod._HIGH_SIGNAL.search(text))
        self.assertTrue(mod._VALUE.search(text))

    def test_telegraphic_compresses_entities_values_markers(self):
        mod = _load("telegraphic_state", "scripts/telegraphic_state.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270115)
        out = mod._telegraph("[EP:9] record this: the pin for Lumen is 42")
        self.assertIn("keys=Lumen", out)
        self.assertIn("vals=42", out)
        self.assertIn("cite=EP:9", out)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
