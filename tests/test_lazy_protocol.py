"""Lazy-grammar transport, tail reassembly and C1 result fingerprints."""

import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bonsai import c1, config, desk_directives, desk_runtime, engine, \
    lazy_protocol, loop, mind_store  # noqa: E402
from bonsai import bonsai_bench as bench  # noqa: E402,E501
import unittest.mock as mock  # noqa: E402
from tests.helpers import HomeSwap  # noqa: E402


class LazyProtocolTest(unittest.TestCase):
    """The wire contract: grammar on, fences restored, fingerprint stored."""

    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self.mind = mind_store.create()["mind_id"]
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.base = self.root / "base.gguf"
        self.adapter = self.root / "adapter.gguf"
        self.grammar = self.root / "grammars" / "lazy.gbnf"
        self.grammar.parent.mkdir(parents=True)
        self.base.write_bytes(b"base-weights")
        self.adapter.write_bytes(b"adapter")
        self.grammar.write_text("root ::= \"ok\"\n", encoding="utf-8")

    @contextmanager
    def _lane(self):
        # Served-model pinning is tested separately over HTTP; offline lanes
        # explicitly opt out so they can hash local artifacts with no server.
        with c1.served_pin(False), c1.model_path(self.base), \
                c1.adapter_path(self.adapter), c1.grammar_path(self.grammar):
            yield

    def test_strip_delta_restores_opening_fence_for_parse(self):
        raw = "The value is 859-381.\n" \
              '{\n"base_revision":17,"ops":[{"op":"pin","key":"value.x",' \
              '"kind":"fact","value":"859-381"}]}\n[/DELTA]'
        restored = lazy_protocol.reassemble(raw)
        self.assertTrue(restored.startswith("[DELTA]\n{"))
        self.assertNotIn("The value", restored.splitlines()[1])
        parsed = desk_directives.parse_reply(restored, state_revision=17)
        self.assertFalse(parsed.violations)
        self.assertEqual(parsed.delta["base_revision"], 17)

    def test_strip_directives_restores_opening_fence_for_parse(self):
        raw = "Opening the page.\n" \
              "ASK what is in the archive?\n[/DIRECTIVES]"
        restored = lazy_protocol.reassemble(raw)
        parsed = desk_directives.parse_reply(restored, state_revision=0)
        self.assertFalse(parsed.violations)
        self.assertEqual(parsed.directives[0]["verb"], "ASK")

    def test_both_removed_fences_restore_in_order(self):
        raw = "Pinning the value.\n" \
              'PIN value.x KIND fact VALUE 859-381\n[/DIRECTIVES]' \
              '\n{\n"base_revision":17,"ops":[{"op":"pin","key":"value.x",' \
              '"kind":"fact","value":"859-381"}]}\n[/DELTA]'
        restored = lazy_protocol.reassemble(raw)
        self.assertLess(restored.index("[DIRECTIVES]"), restored.index("[DELTA]"))
        self.assertIn("[/DIRECTIVES]\n[DELTA]", restored)
        p = desk_directives.parse_reply(restored, state_revision=17)
        self.assertFalse(p.violations, p.summary())
        self.assertEqual(p.directives[0]["verb"], "PIN")

    def test_prose_without_tail_is_never_mutated(self):
        self.assertEqual(lazy_protocol.reassemble("plain prose"), "plain prose")
        self.assertEqual(lazy_protocol.reassemble(""), "")
        self.assertEqual(lazy_protocol.reassemble(None), None)

    def test_reassembly_is_explicit_not_hidden_from_stream(self):
        # The engine still streams the prose; the parser-facing copy is the
        # only one that receives the opening fences.
        raw = "Here it is.\n[DELTA]\n{\n\"base_revision\":17,\"ops\":[]}"
        self.assertEqual(lazy_protocol.reassemble(raw), raw,
                         "no closing fence means no invented fence")

    def test_fingerprint_names_model_adapter_and_grammar(self):
        with self._lane():
            fp = c1.fingerprint()
            state = c1.request_state("stored_result")
        self.assertEqual(fp["profile"], "bonsai-c1")
        self.assertEqual(fp["model"]["sha256"],
                         c1._file_sha256(self.base))
        self.assertEqual(fp["adapter"]["sha256"],
                         c1._file_sha256(self.adapter))
        self.assertEqual(fp["grammar"]["sha256"],
                         c1._file_sha256(self.grammar))
        self.assertEqual(fp["grammar"]["triggers"],
                         ["[DIRECTIVES]", "[DELTA]"])
        self.assertTrue(state["grammar_lazy"])
        self.assertEqual(state["grammar_triggers"],
                         ["[DIRECTIVES]", "[DELTA]"])

    def test_parse_result_carries_the_model_fingerprint(self):
        with self._lane():
            protocol = c1.request_state()
            raw = "The value is 859-381.\n" \
                  '{\n"base_revision":17,"ops":[{"op":"pin","key":"value.x",' \
                  '"kind":"fact","value":"859-381"}]}\n[/DELTA]'
            result = desk_runtime.process_reply(self.mind, raw)
        self.assertEqual(result["model_fingerprint"]["adapter_sha256"],
                         protocol["adapter_sha256"])
        self.assertEqual(result["model_fingerprint"]["grammar_sha256"],
                         protocol["grammar_sha256"])
        stored = c1.read_stored_fingerprint(self.mind)
        self.assertEqual(stored["adapter_sha256"], result["model_fingerprint"]["adapter_sha256"])
        self.assertEqual(stored["grammar_sha256"], result["model_fingerprint"]["grammar_sha256"])

    def test_grade_batch_and_manifest_carry_the_model_fingerprint(self):
        with self._lane():
            fp = {"adapter_sha256": "adapter-a", "grammar_sha256": "grammar-g"}
            case = bench.build_suite(42)[0]
            rep = bench.grade_batch(self.mind, [case],
                                    {case["id"]: "not stated"},
                                    model_fingerprint=fp)
            man = bench.manifest([case], model_fingerprint=fp)
        self.assertEqual(rep["model_fingerprint"], fp)
        self.assertTrue(all(r.get("model_fingerprint") == fp
                            for r in rep["rows"]))
        self.assertEqual(man["model_fingerprint"], fp)

    def test_fingerprint_is_stored_with_the_mind(self):
        with self._lane():
            stored = c1.store_fingerprint(self.mind, kind="desk_turn")
            read = c1.read_stored_fingerprint(self.mind)
        self.assertTrue(stored["fingerprint_id"].startswith("fp-"))
        self.assertEqual(stored["adapter_sha256"], read["adapter_sha256"])
        self.assertEqual(stored["grammar_sha256"], read["grammar_sha256"])
        self.assertEqual(read["fingerprint"]["adapter"]["path"],
                         str(self.adapter))
        self.assertEqual(read["fingerprint"]["grammar"]["path"],
                         str(self.grammar))


class LazyProtocolEngineTest(unittest.TestCase):
    """The harness transport sends the lazy grammar and carries the lane."""

    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self._request = None
        self._streaming = False
        self.mind = mind_store.create()["mind_id"]
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.base = self.root / "base.gguf"
        self.adapter = self.root / "adapter.gguf"
        self.grammar = self.root / "grammars" / "lazy.gbnf"
        self.grammar.parent.mkdir(parents=True)
        self.base.write_bytes(b"base-weights")
        self.adapter.write_bytes(b"adapter")
        self.grammar.write_text("root ::= \"ok\"\n", encoding="utf-8")
        self.served_model = str(self.base)
        self.served_adapter = str(self.adapter)

    def _fake_app(self):
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse
        app = FastAPI()
        parent = self

        @app.get("/props")
        async def props():
            return {"model_path": parent.served_model}

        @app.get("/lora-adapters")
        async def lora():
            return [{"id": 0, "path": parent.served_adapter, "scale": 1.0}]

        @app.post("/v1/chat/completions")
        async def chat(req: Request):
            parent._request = await req.json()
            if parent._streaming:
                text = "here it is.\n{\n\"base_revision\":17,\"ops\":[]}\n[/DELTA]"

                def chunks():
                    for piece in (text[:12], text[12:29], text[29:]):
                        yield 'data: ' + json.dumps({
                            "choices": [{"delta": {"content": piece}}]
                        }) + "\n\n"
                    yield 'data: [DONE]\n\n'

                return StreamingResponse(chunks(),
                                         media_type="text/event-stream")
            return JSONResponse({
                "choices": [{"message": {
                    "content": "value.\n{\n"
                               "\"base_revision\":17,\"ops\":[{\"op\":\"pin\","
                               "\"key\":\"value.x\",\"kind\":\"fact\","
                               "\"value\":\"859-381\"}]}\n[/DELTA]"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5},
                "model": "C1",
            })

        return app

    def _server(self, app, base_url="http://127.0.0.1:9912"):
        import httpx
        import uvicorn
        from threading import Thread
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=9912, log_level="critical"))
        thread = Thread(target=server.run, daemon=True)
        thread.start()
        start = time.monotonic()
        while time.monotonic() - start < 5:
            try:
                httpx.post(base_url + "/v1/chat/completions",
                           headers={"Content-Type": "application/json"},
                           json={})
                break
            except httpx.HTTPError:
                time.sleep(0.02)
        return server, thread

    def test_chat_sends_grammar_and_returns_fingerprint(self):
        self._streaming = False
        with self._lane(), self._profile_url():
            out = engine.chat([{"role": "system", "content": "desk"},
                               {"role": "user", "content": "go"}])
        self.assertTrue(self._request["grammar_lazy"])
        self.assertEqual(self._request["grammar_triggers"],
                         ["[DIRECTIVES]", "[DELTA]"])
        self.assertIn("root ::=", self._request["grammar"])
        self.assertEqual(out["protocol"]["lazy_grammar"], True)
        self.assertEqual(out["protocol"]["adapter_sha256"],
                         c1._file_sha256(self.adapter))
        self.assertEqual(out["protocol"]["grammar_sha256"],
                         c1._file_sha256(self.grammar))
        self.assertTrue(out["protocol"]["profile"]["adapter"]["path"])

    def test_served_model_matches_leave_grammar_on(self):
        self._streaming = False
        with self._lane(), c1.served_pin(True), self._profile_url():
            out = engine.chat([{"role": "system", "content": "desk"},
                               {"role": "user", "content": "go"}])
        self.assertTrue(self._request["grammar_lazy"])
        self.assertIn("root ::=", self._request["grammar"])
        self.assertEqual(out["protocol"]["served"]["ok"], True)
        self.assertEqual(out["protocol"]["served"]["model_ok"], True)
        self.assertEqual(out["protocol"]["served"]["adapter_ok"], True)

    def test_served_model_mismatch_disables_grammar(self):
        self._streaming = False
        self.served_model = "wrong.gguf"
        with self._lane(), c1.served_pin(True), self._profile_url():
            out = engine.chat([{"role": "system", "content": "desk"},
                               {"role": "user", "content": "go"}])
        self.assertNotIn("grammar_lazy", self._request)
        self.assertNotIn("grammar", self._request)
        self.assertEqual(out["protocol"]["lazy_grammar"], False)
        self.assertEqual(out["protocol"]["served"]["ok"], False)
        self.assertEqual(out["protocol"]["served"]["model_ok"], False)
        self.assertEqual(out["protocol"]["served"]["adapter_ok"], True)

    def test_served_adapter_mismatch_disables_grammar(self):
        self._streaming = False
        self.served_adapter = "wrong.gguf"
        with self._lane(), c1.served_pin(True), self._profile_url():
            out = engine.chat([{"role": "system", "content": "desk"},
                               {"role": "user", "content": "go"}])
        self.assertNotIn("grammar_lazy", self._request)
        self.assertNotIn("grammar", self._request)
        self.assertEqual(out["protocol"]["served"]["ok"], False)
        self.assertEqual(out["protocol"]["served"]["model_ok"], True)
        self.assertEqual(out["protocol"]["served"]["adapter_ok"], False)

    def test_streaming_chunks_and_protocol_event_are_complete(self):
        self._streaming = True
        with self._lane():
            old_url = config.ENGINE_URL
            config.ENGINE_URL = "http://127.0.0.1:9912/v1"
            app = self._fake_app()
            server, thread = self._server(app)
            time.sleep(0.8)
            try:
                events = list(engine.stream_chat(
                    [{"role": "system", "content": "desk"},
                     {"role": "user", "content": "go"}]))
            finally:
                config.ENGINE_URL = old_url
                server.should_exit = True
                thread.join(timeout=3)
        text = "".join(e["delta"] for e in events if e["type"] == "text")
        self.assertTrue(text.endswith("[/DELTA]"))
        protocol = [e for e in events if e["type"] == "protocol"]
        self.assertEqual(len(protocol), 1)
        self.assertEqual(protocol[0]["state"]["grammar_sha256"],
                         c1._file_sha256(self.grammar))
        self.assertEqual(self._request["grammar_lazy"], True)

    @contextmanager
    def _lane(self):
        # These tests exercise the transport itself; served-model matching is
        # tested separately with real HTTP probes below.
        with c1.served_pin(False), c1.model_path(self.base), \
                c1.adapter_path(self.adapter), c1.grammar_path(self.grammar):
            yield

    def test_turn_invocation_rows_carry_the_model_fingerprint(self):
        pointer = {}
        with self._lane():
            protocol = c1.request_state()
            fingerprint = protocol["fingerprint"]
            fake_stream = self._fake_stream(fingerprint)
            with mock.patch("bonsai.loop.stream_chat", fake_stream):
                events = list(loop.run_turn(
                    self.mind, "t", "go", session=self.mind, window=4096,
                    max_steps=1, memory_pointer=pointer))
        self.assertTrue(any(
            e["type"] == "done" and e["status"] == "completed"
            for e in events))
        self.assertTrue(pointer["invocations"])
        row_fp = pointer["invocations"][0]["model_fingerprint"]
        self.assertEqual(row_fp["fingerprint"], fingerprint)
        self.assertEqual(row_fp["adapter_sha256"],
                         fingerprint["adapter"]["sha256"])
        self.assertEqual(row_fp["grammar_sha256"],
                         fingerprint["grammar"]["sha256"])
        self.assertEqual(pointer["model_fingerprint"], row_fp)

    @staticmethod
    def _fake_stream(fingerprint):
        def stream(messages, *, tools=None, temperature=None,
                   max_tokens=None, protocol=None):
            yield {"type": "text", "delta": "value.\n"}
            yield {"type": "protocol", "state": {
                "fingerprint": fingerprint,
                "grammar_lazy": True,
                "adapter_sha256": fingerprint["adapter"]["sha256"],
                "grammar_sha256": fingerprint["grammar"]["sha256"]}}
        return stream

    def _profile_url(self):
        old_url = config.ENGINE_URL
        config.ENGINE_URL = "http://127.0.0.1:9912/v1"
        app = self._fake_app()
        server, thread = self._server(app)
        time.sleep(0.8)

        class Context:
            def __enter__(self):
                return True

            def __exit__(self, *args):
                config.ENGINE_URL = old_url
                server.should_exit = True
                thread.join(timeout=3)

        return Context()


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
