import json
import sys
import unittest
from pathlib import Path
import unittest.mock as mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import desk_runtime, loop, mind_store  # noqa: E402
from tests.helpers import HomeSwap, fake_c1_lane  # noqa: E402


class LoopWiringTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self._lane_cm = fake_c1_lane()
        self.lane = self._lane_cm.__enter__()
        self.addCleanup(lambda: self._lane_cm.__exit__(None, None, None))
        self.mind = mind_store.create()["mind_id"]

    def test_pending_expansion_survives_single_build(self):
        item = mind_store.memory_add(self.mind, tier="L2", kind="note",
                                     text="PAGED-MARKER pool is 16",
                                     salience=3.0)
        desk_runtime.add_pending_expansion(self.mind, f"mem:{item['item_id']}")
        captured = []

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            captured.append(messages)
            yield {"type": "text", "delta": "done"}
            yield {"type": "protocol", "state": {}}

        with mock.patch("bonsai.loop.stream_chat", fake_stream):
            events = list(loop.run_turn(
                self.mind, "t", "go", session=self.mind, window=8192,
                max_steps=1, memory_pointer={}))
        self.assertTrue(any(e.get("type") == "done" for e in events))
        self.assertTrue(captured)
        rendered = "\n".join(m.get("content", "") for m in captured[0])
        self.assertIn("PAGED-MARKER", rendered)
        # The queue is consumed by the single build, not by a prebuild.
        self.assertEqual(desk_runtime.pending_expansions(self.mind), [])

    def test_two_step_tool_output_is_committed_and_recompiled(self):
        calls = []

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            calls.append(json.loads(json.dumps(messages)))
            if len(calls) == 1:
                yield {"type": "tool_calls", "calls": [{
                    "id": "call-1", "name": "run_shell",
                    "arguments": json.dumps({"command": "echo ToolOutputMarker"})
                }]}
            else:
                yield {"type": "text", "delta": "finished"}
            yield {"type": "protocol", "state": {}}

        with mock.patch("bonsai.loop.stream_chat", fake_stream):
            events = list(loop.run_turn(
                self.mind, "t", "go", session=self.mind, window=8192,
                max_steps=2, memory_pointer={}))
        self.assertEqual(len(calls), 2)
        second_prompt = json.dumps(calls[1])
        self.assertIn("ToolOutputMarker", second_prompt)
        desk_events = [e for e in events if e.get("type") == "desk"]
        self.assertEqual([e["step"] for e in desk_events], [0, 1])
        self.assertTrue(any(e.get("type") == "tool_end" for e in events))
        self.assertTrue(any(e.get("type") == "done" and
                            e.get("status") == "completed" for e in events))
        # The intermediate assistant/tool rows are durable, not only in the
        # local message list.
        with mind_store._Conn(self.mind) as con:
            n = con.execute("SELECT count(*) FROM events WHERE ext_id LIKE 'turn/t/%'"
                            " OR ext_id LIKE 'turn/t/%'").fetchone()[0]
        self.assertGreaterEqual(n, 2)

    def test_endpoint_pages_low_salience_expansion(self):
        from fastapi.testclient import TestClient
        from bonsai import bonsai_store as store, desk_runtime, harness_app

        rec = store.create(title="endpoint")
        sid = rec["id"]
        mind_store.create(sid)
        for i in range(40):
            mind_store.memory_add(
                sid, tier="L2", kind="note",
                text=f"high-salience filler {i} " + ("padding " * 250),
                salience=3.0 + i / 100.0)
        item = mind_store.memory_add(
            sid, tier="L2", kind="note",
            text="LOW-SALIENCE-PAGED-MARKER " + ("padding " * 250),
            salience=0.1)
        desk_runtime.add_pending_expansion(sid, f"mem:{item['item_id']}")
        captured = []

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            captured.append(json.loads(json.dumps(messages)))
            yield {"type": "text", "delta": "done"}
            yield {"type": "protocol", "state": {}}

        with mock.patch("bonsai.loop.stream_chat", fake_stream):
            client = TestClient(harness_app.build_app())
            r = client.post("/api/turn", json={"session": sid, "text": "go"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("data:", r.text)
        self.assertTrue(captured)
        prompt = json.dumps(captured[0])
        self.assertIn(f"@mem:{item['item_id']} DEPTH full", prompt)
        self.assertIn("LOW-SALIENCE-PAGED-MARKER", prompt)
        self.assertEqual(desk_runtime.pending_expansions(sid), [])

    def test_endpoint_builds_desk_once_from_loop(self):
        import traceback
        from fastapi.testclient import TestClient
        from bonsai import bonsai_store as store, desk_runtime, harness_app

        rec = store.create(title="one-build")
        sid = rec["id"]
        mind_store.create(sid)
        calls = []
        orig_build = desk_runtime.build_request

        def wrapper(*args, **kwargs):
            stack = traceback.extract_stack()
            calls.append(any(Path(f.filename).name == "loop.py" for f in stack))
            return orig_build(*args, **kwargs)

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            yield {"type": "text", "delta": "done"}
            yield {"type": "protocol", "state": {}}

        with mock.patch.object(desk_runtime, "build_request", wrapper), \
                mock.patch("bonsai.loop.stream_chat", fake_stream):
            client = TestClient(harness_app.build_app())
            r = client.post("/api/turn", json={"session": sid, "text": "go"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(calls))

    def test_run_turn_processes_directives_without_app(self):
        reply = ("Answer.\n[DELTA]\n"
                 '{"base_revision":"0","ops":[{"op":"pin","key":"answer.value",'
                 '"kind":"value","value":"42"}],"evidence":[]}\n[/DELTA]')

        def fake_stream(messages, *, tools=None, temperature=None,
                        max_tokens=None, protocol=None):
            yield {"type": "text", "delta": reply}
            yield {"type": "protocol", "state": {}}

        with mock.patch("bonsai.loop.stream_chat", fake_stream):
            events = list(loop.run_turn(
                self.mind, "t", "go", session=self.mind, window=8192,
                max_steps=1, memory_pointer={}))
        directives = [e for e in events if e.get("type") == "directives"]
        self.assertTrue(directives, events)
        self.assertTrue(directives[0]["result"]["delta"]["ok"])
        pins = mind_store.get_pins(self.mind, "answer.value")
        self.assertEqual(pins[0]["value"], "42")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
