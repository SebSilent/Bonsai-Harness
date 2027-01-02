import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPEC = importlib.util.spec_from_file_location(
    "render_curve_svg", ROOT / "scripts" / "render_curve_svg.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


class CurveSvgTest(unittest.TestCase):
    def test_render_from_minimal_data(self):
        data = {
            "seed": 1,
            "git_commit": "abc",
            "lane": "base",
            "windows": [16384, 8192],
            "episode_lengths": [10, 100],
            "summary": {
                "arms": {
                    arm: {
                        "16384": {"episodes": {"10": {"passed": 1, "total": 1, "prompt_tokens_actual_avg": 100},
                                               "100": {"passed": 1, "total": 1, "prompt_tokens_actual_avg": 200}}},
                        "8192": {"episodes": {"10": {"passed": 0, "total": 1, "prompt_tokens_actual_avg": 80},
                                              "100": {"passed": 0, "total": 1, "prompt_tokens_actual_avg": 160}}},
                    } for arm in mod.ARMS
                }
            },
        }
        success, prompt = mod.render(data)
        self.assertTrue(success.startswith("<svg"))
        self.assertTrue(prompt.startswith("<svg"))
        self.assertIn("desk", success)
        self.assertIn("Actual prompt tokens", prompt)

    def test_main_writes_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_path = root / "curve-data.json"
            data_path.write_text(json.dumps({
                "seed": 2, "git_commit": "def", "lane": "base",
                "windows": [16384], "episode_lengths": [10],
                "summary": {"arms": {arm: {"16384": {"episodes": {"10": {
                    "passed": 1, "total": 1, "prompt_tokens_actual_avg": 123}}}}
                    for arm in mod.ARMS}},
            }), encoding="utf-8")
            old_argv = sys.argv
            sys.argv = ["render_curve_svg.py", "--data", str(data_path),
                        "--success-out", str(root / "success.svg"),
                        "--prompt-out", str(root / "prompt.svg")]
            try:
                rc = mod.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            self.assertIn("<svg", (root / "success.svg").read_text(encoding="utf-8"))
            self.assertIn("<svg", (root / "prompt.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
