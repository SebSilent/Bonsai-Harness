import os
import sys
import tempfile
import unittest
from pathlib import Path
import unittest.mock as mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import c1, config, loop, mind_store  # noqa: E402
from tests.helpers import HomeSwap, fake_c1_lane  # noqa: E402


class PortabilityTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self.mind = mind_store.create()["mind_id"]

    def test_c1_lane_requires_all_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base.gguf"
            adapter = root / "adapter.gguf"
            grammar = root / "lazy.gbnf"
            base.write_bytes(b"base")
            adapter.write_bytes(b"adapter")
            # grammar missing
            with c1.served_pin(False), c1.model_path(base), c1.adapter_path(adapter), \
                    c1.grammar_path(grammar):
                self.assertFalse(c1.enabled())
            grammar.write_text("root ::= \"ok\"\n", encoding="utf-8")
            with c1.served_pin(False), c1.model_path(base), c1.adapter_path(adapter), \
                    c1.grammar_path(grammar):
                self.assertTrue(c1.enabled())

    def test_env_zero_forces_generic_mode(self):
        with fake_c1_lane():
            with mock.patch.dict(os.environ, {"BONSAI_C1_LAZY": "0"}):
                self.assertFalse(c1.enabled())
                state = c1.generic_request_state()
                self.assertFalse(state["grammar_lazy"])
                self.assertIsNone(state["grammar"])

    def test_exact_tokens_false_for_ternary_engine(self):
        from bonsai import tokens
        with mock.patch.object(tokens, "_encoder", lambda: object()), \
                mock.patch.object(config, "ENGINE_NAME", "ternary-bonsai-27b"):
            self.assertFalse(tokens.exact())
        with mock.patch.object(tokens, "_encoder", lambda: object()), \
                mock.patch.dict(os.environ, {"BONSAI_TOKENIZER": "cl100k"}):
            self.assertTrue(tokens.exact())

    def test_generic_engine_turn_completes_without_c1_artifacts(self):
        missing = Path(tempfile.mkdtemp()) / "missing.gguf"
        with mock.patch.dict(os.environ, {
                "BONSAI_C1_MODEL": str(missing),
                "BONSAI_C1_ADAPTER": str(missing),
                "BONSAI_C1_LAZY_GRAMMAR": str(missing),
        }, clear=False):
            self.assertFalse(c1.enabled())
            pointer = {}

            def fake_stream(messages, *, tools=None, temperature=None,
                            max_tokens=None, protocol=None):
                yield {"type": "text", "delta": "ok"}
                yield {"type": "protocol", "state": {
                    "grammar_lazy": False,
                    "fingerprint": protocol.get("fingerprint") if protocol else {}}}

            old_url = config.ENGINE_URL
            config.ENGINE_URL = "http://127.0.0.1:1/v1"
            try:
                with mock.patch("bonsai.loop.stream_chat", fake_stream):
                    events = list(loop.run_turn(
                        self.mind, "t", "go", session=self.mind, window=4096,
                        max_steps=1, memory_pointer=pointer))
            finally:
                config.ENGINE_URL = old_url
            self.assertTrue(any(e["type"] == "done" and e["status"] == "completed"
                                for e in events))
            self.assertTrue(pointer["invocations"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
