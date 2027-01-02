import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import mind_store, rl_env  # noqa: E402
from tests.helpers import HomeSwap  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RLEnvTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self.mind = mind_store.create()["mind_id"]

    def test_step_processes_delta_and_reward(self):
        def reward_fn(mind_id, task, reply, result):
            return {"reward": 1.5, "success": True, "done": True,
                    "accepted_delta": bool((result.get("delta") or {}).get("ok")),
                    "accepted_directives": 0, "violations": 0,
                    "rejected": False}
        env = rl_env.RLEnv(self.mind, "task", reward_fn=reward_fn)
        env.reset(1, {"id": "case"})
        reply = ('[DELTA]\n{"base_revision":"0","ops":[{"op":"pin",'
                 '"key":"answer.value","kind":"value","value":"42"}],'
                 '"evidence":[]}\n[/DELTA]')
        obs, reward, done, info = env.step(reply)
        self.assertTrue(done)
        self.assertEqual(reward, 1.5)
        self.assertTrue(info["accepted_delta"])
        self.assertEqual(mind_store.get_pins(self.mind, "answer.value")[0]["value"], "42")

    def test_production_module_does_not_import_bench(self):
        text = (ROOT / "bonsai" / "rl_env.py").read_text(encoding="utf-8")
        self.assertNotIn("bonsai_bench", text)


class PhaseDScriptTest(unittest.TestCase):
    def test_harvest_defaults(self):
        mod = _load("rl_harvest", "scripts/rl_harvest.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270111)
        self.assertEqual(mod.FAMILIES, ("N1", "N2"))

    def test_sft_package_defaults(self):
        mod = _load("sft_package", "scripts/sft_package.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270111)

    def test_rlvr_defaults(self):
        mod = _load("rlvr_loop", "scripts/rlvr_loop.py")
        self.assertEqual(mod.DEFAULT_SEED, 20270112)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
