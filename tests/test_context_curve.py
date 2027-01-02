import importlib.util
import sys
import unittest
import unittest.mock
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

    def test_prefix_cache_probe_uses_metrics_and_usage(self):
        case = {"id": "fam-N1-needle-v1/0000", "question": "q",
                "turns": [{"marker": "EP:0", "text": "record this: the pin for A is 1"}]}
        metrics = [
            {"prompt_tokens_total": 0, "prompt_tokens_cached_total": 0},
            {"prompt_tokens_total": 100, "prompt_tokens_cached_total": 0},
            {"prompt_tokens_total": 100, "prompt_tokens_cached_total": 0},
            {"prompt_tokens_total": 180, "prompt_tokens_cached_total": 80},
        ]
        streams = [
            {"reply": "ok", "usage": {"prompt_tokens": 100,
                                      "prompt_tokens_details": {"cached_tokens": 0}},
             "ttft_s": 0.2, "wall_s": 1.0},
            {"reply": "ok", "usage": {"prompt_tokens": 100,
                                      "prompt_tokens_details": {"cached_tokens": 80}},
             "ttft_s": 0.1, "wall_s": 0.7},
        ]
        with unittest.mock.patch.object(mod, "_metrics_snapshot", lambda url: metrics.pop(0)), \
                unittest.mock.patch.object(mod, "_stream_first_token", lambda url, messages, **kw: streams.pop(0)), \
                unittest.mock.patch.object(mod, "_messages_for_arm", lambda arm, case, mind, **kw: ([{"role": "user", "content": "x"}], 100, False)):
            out = mod._prefix_cache_probe("http://engine/v1", case, "mind",
                                         window=1024, steps=2,
                                         fingerprint={})
        self.assertEqual(out["steps"], 2)
        self.assertEqual(out["rows"][0]["cache_hit_rate"], 0.0)
        self.assertEqual(out["rows"][1]["cache_hit_rate"], 0.5)
        self.assertEqual(out["ttft_delta"], -0.1)

    def test_truncate_to_budget_is_bounded(self):
        text = "\n".join(f"line {i} padding padding padding" for i in range(100))
        clipped, used, truncated = mod._truncate_to_budget(text, 40)
        self.assertTrue(truncated)
        self.assertLessEqual(used, 40)
        self.assertLess(len(clipped), len(text))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
