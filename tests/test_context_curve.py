import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPEC = importlib.util.spec_from_file_location(
    "context_curve", ROOT / "scripts" / "context_curve.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class ContextCurveScriptTest(unittest.TestCase):
    def test_arms_and_defaults(self):
        self.assertEqual(mod.ARMS, ("desk", "transcript", "digest", "rag"))
        self.assertEqual(mod.DEFAULT_SEED, 20270103)
        self.assertIn(16384, mod.WINDOWS)
        self.assertIn(512, mod.WINDOWS)
        self.assertIn(1000, mod.EPISODES)

    def test_kill_criterion_flags_desk_growth(self):
        rows = [
            {"arm": "desk", "window": 16384, "episode_length": 10,
             "prompt_tokens_actual": 1000, "passed": True, "wall_s": 1},
            {"arm": "desk", "window": 16384, "episode_length": 100,
             "prompt_tokens_actual": 2000, "passed": True, "wall_s": 1},
        ]
        summary = mod.summarize(rows)
        verdict = mod.kill_criterion(summary)
        self.assertEqual(verdict["flat_cost_claim"], "wounded")
        self.assertTrue(verdict["wounded_cells"])

    def test_truncate_to_budget_is_bounded(self):
        text = "\n".join(f"line {i} padding padding padding" for i in range(100))
        clipped, used, truncated = mod._truncate_to_budget(text, 40)
        self.assertTrue(truncated)
        self.assertLessEqual(used, 40)
        self.assertLess(len(clipped), len(text))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
