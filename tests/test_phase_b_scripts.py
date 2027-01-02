import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PhaseBScriptsTest(unittest.TestCase):
    def test_crash_resume_protocol_defaults(self):
        mod = _load("crash_resume_chaos", "scripts/crash_resume_chaos.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270104)
        self.assertEqual(mod.STEPS, ("record", "perceive", "recall",
                                     "deliberate", "commit", "verify-final"))

    def test_crash_resume_do_step_is_durable(self):
        mod = _load("crash_resume_chaos", "scripts/crash_resume_chaos.py")
        with tempfile.TemporaryDirectory() as td:
            home = str(Path(td) / "home")
            Path(home).mkdir()
            for i in range(len(mod.STEPS)):
                out = mod._do_step(home, "m1", "t1", i)
                self.assertTrue(out.get("ok"), out)

    def test_cross_model_defaults(self):
        mod = _load("cross_model_transfer", "scripts/cross_model_transfer.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270105)
        case = mod._build_case(mod.DEFAULT_SEED)
        self.assertEqual(case["family"], "fam-N1-needle-v1")
        self.assertTrue(case["answer_key"]["value"])

    def test_cold_start_defaults(self):
        mod = _load("cold_start_resume", "scripts/cold_start_resume.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270106)
        case = mod._case(mod.DEFAULT_SEED)
        self.assertGreaterEqual(len(case["turns"]), 100)
        self.assertTrue(any(t.get("facts") for t in case["turns"][:10]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
