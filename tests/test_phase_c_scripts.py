import importlib.util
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


class PhaseCScriptsTest(unittest.TestCase):
    def test_context_floor_defaults_and_summarize(self):
        mod = _load("context_floor", "scripts/context_floor.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270107)
        self.assertEqual(mod.BUDGETS, (512, 256, 128, 64))
        rows = [
            {"budget": 512, "task": "N1", "status": "ok", "passed": True,
             "prompt_tokens_actual": 400},
            {"budget": 512, "task": "N2", "status": "ok", "passed": True,
             "prompt_tokens_actual": 450},
            {"budget": 256, "task": "N1", "status": "ok", "passed": True,
             "prompt_tokens_actual": 200},
            {"budget": 256, "task": "N2", "status": "ok", "passed": False,
             "prompt_tokens_actual": 220},
        ]
        out = mod.summarize(rows)
        self.assertEqual(out["floor"], 512)
        self.assertEqual(out["verdict"], "kept")

    def test_contract_ablation_rewrites_contract(self):
        mod = _load("contract_ablation", "scripts/contract_ablation.py")
        built = {
            "messages": [{"role": "system", "content":
                          "=== HEADER ===\nx=== /HEADER ===\n"
                          "=== OPERATING_CONTRACT ===\nlong text\n"
                          "=== /OPERATING_CONTRACT ===\n=== PERCEPT ===\ngo\n"}],
            "desk": {"rendered": "placeholder"},
        }
        minimal = mod._ablate(built, "minimal")
        self.assertIn(mod.MINIMAL_CONTRACT, minimal["messages"][0]["content"])
        self.assertNotIn("long text", minimal["messages"][0]["content"])
        none = mod._ablate(built, "none")
        self.assertNotIn("OPERATING_CONTRACT", none["messages"][0]["content"])

    def test_percept_only_focus_parser(self):
        mod = _load("percept_only", "scripts/percept_only.py")
        reply = "FOCUS mem:abc DEPTH full\nFOCUS mem:def\nanswer"
        self.assertEqual(mod._focus_refs(reply), ["mem:abc", "mem:def"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
