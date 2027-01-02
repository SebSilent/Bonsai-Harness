import sys
import unittest
from pathlib import Path
import unittest.mock as mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import c1  # noqa: E402
from tests.helpers import HomeSwap, fake_c1_lane  # noqa: E402


class ServedFingerprintTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self._lane_cm = fake_c1_lane()
        self.lane = self._lane_cm.__enter__()
        self.addCleanup(lambda: self._lane_cm.__exit__(None, None, None))

    def _http(self, mapping):
        def fake(root, path):
            return mapping.get(path)
        return mock.patch.object(c1, "_http_json_at", fake)

    def test_no_served_adapter_nulls_adapter_hash(self):
        with self._http({
                "/v1/models": {"data": [{"id": "base-model"}]},
                "/props": {"model_path": "/other/base.gguf"},
                "/lora-adapters": [],
        }):
            fp = c1.served_fingerprint("http://127.0.0.1:9/v1",
                                       expect_adapter=True,
                                       grammar_mode="lazy", lane="c1")
        self.assertIsNone(fp["adapter_sha256"])
        self.assertFalse(fp["served_ok"])
        self.assertIn("adapter not confirmed", fp["reason"])
        self.assertEqual(fp["local_artifacts"]["adapter_sha256"],
                         c1._file_sha256(self.lane["adapter"]))

    def test_served_adapter_confirms_hash(self):
        with self._http({
                "/v1/models": {"data": [{"id": "c1-model"}]},
                "/props": {"model_path": str(self.lane["base"])},
                "/lora-adapters": [{"path": str(self.lane["adapter"]),
                                    "scale": 1.0}],
        }):
            fp = c1.served_fingerprint("http://127.0.0.1:9/v1",
                                       expect_adapter=True,
                                       grammar_mode="lazy", lane="c1")
        self.assertEqual(fp["adapter_sha256"],
                         c1._file_sha256(self.lane["adapter"]))
        self.assertTrue(fp["served_ok"])

    def test_base_lane_has_no_adapter_hash(self):
        with self._http({
                "/v1/models": {"data": [{"id": "base-model"}]},
                "/props": {"model_path": str(self.lane["base"])},
                "/lora-adapters": [{"path": str(self.lane["adapter"]),
                                    "scale": 1.0}],
        }):
            fp = c1.served_fingerprint("http://127.0.0.1:9/v1",
                                       expect_adapter=False,
                                       grammar_mode="plain", lane="base")
        self.assertIsNone(fp["adapter_sha256"])
        self.assertIsNone(fp["grammar_sha256"])
        self.assertIn("base lane", fp["reason"])
        self.assertIn("plain lane", fp["reason"])

    def test_old_result_fingerprint_path_would_claim_local_adapter(self):
        # The old local-file fingerprint asserted adapter presence even when
        # the served engine had no adapter. The new served fingerprint must not.
        with self._http({
                "/v1/models": {"data": [{"id": "base-model"}]},
                "/props": {"model_path": "/other/base.gguf"},
                "/lora-adapters": [],
        }):
            fp = c1.served_fingerprint("http://127.0.0.1:9/v1",
                                       expect_adapter=True,
                                       grammar_mode="plain", lane="c1")
            old_like = c1.result_fingerprint("desk_turn")
        self.assertIsNone(fp["adapter_sha256"])
        self.assertIsNotNone(old_like["adapter_sha256"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
