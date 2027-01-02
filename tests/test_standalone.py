"""The standalone harness: imports, store, desk compile, loop, transport."""

import json
import unittest

from bonsai import config, desk_compiler, mind_store
from tests.helpers import HomeSwap  # noqa


class StandaloneTest(unittest.TestCase):
    def setUp(self):
        self._swap = HomeSwap()
        self.addCleanup(self._swap.cleanup)
        self.mind = mind_store.create()["mind_id"]

    def test_all_modules_import_from_the_bonsai_package(self):
        import bonsai.loop, bonsai.engine, bonsai.tools  # noqa: F401
        import bonsai.harness_app  # noqa: F401
        self.assertTrue(True)

    def test_events_land_in_the_session_mind(self):
        mind_store.record_event(self.mind, ext_id="e1", role="user", text="x")
        with mind_store._Conn(self.mind) as con:
            n = con.execute("SELECT count(*) FROM events").fetchone()[0]
        self.assertEqual(n, 1)

    def test_desk_compiles_under_the_standalone_config(self):
        mind_store.apply_commit(self.mind, commit_id="c1",
                                delta={"ops": [{"op": "save", "key": "pool",
                                                "tier": "L2",
                                                "body": "pool is 16"}]},
                                base_revision=0)
        d = desk_compiler.compile_desk(self.mind, "t", "go", "DELIBERATE",
                                       "bonsai", 4096, mode="v1")
        self.assertIn("pool is 16", d["rendered"])
        self.assertEqual(d["contract"]["version"], "v1.0")

    def test_engine_transport_speaks_openai(self):
        # a tiny fake server proves the wire + the folding invariant
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(req: Request):
            b = await req.json()
            self.assertEqual(b["messages"][0]["role"], "system")
            content = " ".join(m["content"] for m in b["messages"]
                               if m["role"] == "system")
            self.assertIn("OPERATING_CONTRACT", content)
            return JSONResponse({"choices": [{"message": {"content":
                                                       "done."},
                                             "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 3,
                                          "completion_tokens": 1}})

        old_url = config.ENGINE_URL
        config.ENGINE_URL = "http://127.0.0.1:9991/v1"
        import time
        import uvicorn
        from threading import Thread
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1",
                                               port=9991, log_level="critical"))
        t = Thread(target=server.run, daemon=True)
        t.start()
        time.sleep(0.8)
        try:
            from bonsai import engine
            out = engine.chat([{"role": "system",
                                "content": "OPERATING_CONTRACT x"},
                               {"role": "user", "content": "go"}])
            self.assertEqual(out["text"], "done.")
        finally:
            config.ENGINE_URL = old_url
            server.should_exit = True
            t.join(timeout=3)
