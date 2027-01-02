import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
import unittest.mock as mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import config  # noqa: E402
from tests.helpers import HomeSwap, fake_c1_lane  # noqa: E402


def load_module():
    spec = importlib.util.spec_from_file_location(
        "p1_matrix", ROOT / "scripts" / "p1_matrix.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class P1MatrixScriptTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self._lane_cm = fake_c1_lane()
        self.lane = self._lane_cm.__enter__()
        self.addCleanup(lambda: self._lane_cm.__exit__(None, None, None))
        self.mod = load_module()

    def test_run_probe_records_report_and_returncode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probe = root / "probe.py"
            out = root / "report.json"
            probe.write_text(
                "import json, sys\n"
                "out=sys.argv[-1]\n"
                "json.dump({'cases':2,'passed':1,'failure_totals':{'x':1}}, open(out,'w'))\n",
                encoding="utf-8")
            res = self.mod._run_probe(probe, 9999, "lazy", out)
            self.assertEqual(res["mode"], "lazy")
            self.assertEqual(res["returncode"], 0)
            self.assertEqual(res["cases"], 2)
            self.assertEqual(res["passed"], 1)
            self.assertTrue(out.is_file())

    def test_main_writes_manifest_with_fingerprints(self):
        old_url = config.ENGINE_URL
        config.ENGINE_URL = "http://127.0.0.1:9999/v1"
        self.addCleanup(setattr, config, "ENGINE_URL", old_url)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            probe = root / "probe.py"
            manifest = root / "manifest.json"
            probe.write_text(
                "import json, sys\n"
                "out=sys.argv[-1]\n"
                "json.dump({'cases':1,'passed':1,'failure_totals':{}}, open(out,'w'))\n",
                encoding="utf-8")
            old_argv = sys.argv
            sys.argv = ["p1_matrix.py", "--port", "9999", "--probe", str(probe),
                        "--out", str(manifest), "--modes", "lazy"]
            try:
                rc = self.mod.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(rc, 0)
            data = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(data["probe"], "m003")
            self.assertEqual(data["engine"]["port"], 9999)
            self.assertIn("adapter_sha256", data["harness"]["local_artifacts"])
            self.assertIn("grammar_sha256", data["harness"]["local_artifacts"])
            self.assertIn("lazy", data["harness"]["served_fingerprints"])
            self.assertEqual(data["runs"][0]["mode"], "lazy")
            self.assertIn("model_fingerprint", data["runs"][0])
            self.assertEqual(data["runs"][0]["passed"], 1)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
