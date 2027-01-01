"""The standalone Bonsai harness web app.

This is the whole product surface for the Bonsai models: its own sessions,
the desk-driven SSE turn (which is the DEFAULT request — `desk_mode`), the
directive seam (the model\'s FOCUS pages queue and are honoured in the next
desk; SAVE/PIN/DELTA ride the pipeline), the episodic-memory inspector, the
.mind inspector (H-017), invocation accounting, and the engine picker.

Everything lives in the harness's own home; nothing is shared with any other install.
"""

from __future__ import annotations

import json
import threading
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import (HTMLResponse, JSONResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles

from . import (bonsai_store as store, c1, desk_directives, desk_runtime,
               long_context, loop, mind_daemons, mind_search, mind_store,
               session_memory)
from . import config

_PREF_KEY = "harness"
_STOP: dict[str, threading.Event] = {}
_STOP_LOCK = threading.Lock()


def _settings() -> dict:
    return {**{"model": config.ENGINE_NAME, "memoryBudget": 600},
            **(config.prefs().get(_PREF_KEY) or {})}


def _save_settings(patch: dict) -> dict:
    current = _settings()
    for k, v in (patch or {}).items():
        if k in ("model", "memoryBudget"):
            current[k] = v
    config.save_prefs({_PREF_KEY: current})
    if "memoryBudget" in (patch or {}):
        try:
            session_memory.set_enabled(True)
        except Exception:  # noqa: BLE001
            pass
    return current


def build_app() -> FastAPI:
    app = FastAPI(title="Bonsai harness", docs_url=None, redoc_url=None)
    static_dir = config.STATIC_DIR
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)),
                  name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        page = static_dir / "index.html"
        if not page.exists():
            return HTMLResponse("<h1>Bonsai harness</h1><p>static missing</p>",
                                status_code=500)
        return HTMLResponse(page.read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    @app.get("/api/models")
    def models():
        name = config.ENGINE_NAME or "bonsai"
        return {"ok": True, "models": [{"id": name, "name": "bonsai engine",
                                        "provider": "engine"}]}

    @app.get("/api/engine")
    def engine_health():
        import httpx
        try:
            with httpx.Client(timeout=4) as client:
                r = client.get(config.ENGINE_URL.rstrip("/") + "/models")
            return {"ok": True, "status": r.status_code,
                    "engine": config.ENGINE_URL}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "engine": config.ENGINE_URL,
                    "error": f"{type(exc).__name__}: {exc}"[:160]}

    @app.get("/api/settings")
    def get_settings():
        return {"ok": True, "settings": _settings()}

    @app.put("/api/settings")
    async def put_settings(req: Request):
        return {"ok": True, "settings": _save_settings(await req.json())}

    # sessions
    @app.get("/api/sessions")
    def sessions():
        rows = store.list_sessions()
        return {"ok": True, "sessions": [
            {"id": r["id"], "title": r.get("title") or "New session",
             "model": r.get("model") or "", "updated": r.get("updated") or 0}
            for r in rows]}

    @app.post("/api/sessions")
    async def create_session(req: Request):
        body = await req.json()
        rec = store.create(title=str(body.get("title") or "Bonsai session"))
        return {"ok": True, "session": {"id": rec["id"], "title": rec["title"],
                                        "model": rec.get("model"),
                                        "messages": []}}

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        rec = store.get(sid)
        if not rec:
            return JSONResponse({"ok": False, "error": "no such session"},
                                status_code=404)
        return {"ok": True, "session": {"id": rec["id"], "title": rec["title"],
                                        "model": rec.get("model") or "",
                                        "messages": rec.get("messages") or []}}

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: str):
        session_memory.forget_session(sid)
        try:
            mind_store.drop(sid)
        except Exception:  # noqa: BLE001
            pass
        store.remove(sid)
        return {"ok": True}

    # inspectors
    @app.get("/api/memory/{sid}")
    def memory_report(sid: str):
        return {"ok": True, "report": session_memory.report(sid)}

    @app.get("/api/mind/{sid}")
    def mind_report(sid: str):
        try:
            mind_store.create(sid)
            searches = []
            with mind_store._Conn(sid) as con:
                searches = [dict(r) for r in con.execute(
                    "SELECT search_id, question, status, steps FROM searches"
                    " ORDER BY ts DESC LIMIT 6")]
            doctrine = [dict(r) for r in mind_store._Conn(sid).con.execute(
                "SELECT doctrine_id, title, status, version FROM doctrine"
                " ORDER BY created DESC LIMIT 6")] \
                if False else []
            with mind_store._Conn(sid) as con:
                doctrine = [dict(r) for r in con.execute(
                    "SELECT doctrine_id, title, status, version FROM doctrine"
                    " ORDER BY created DESC LIMIT 6")]
            return {"ok": True, "mind": {
                "events": mind_store.event_count(sid),
                "revision": mind_store.revision(sid),
                "ledger": mind_store.ledger_all(sid),
                "pins": mind_store.get_pins(sid),
                "tasks": mind_store.task_list(sid),
                "scratch": mind_store.scratch_all(sid),
                "verdicts": mind_store.recent_commit_verdicts(sid),
                "conflicts": mind_daemons.open_conflicts(sid),
                "prefetch": mind_daemons.prefetch_stats(sid),
                "searches": searches, "doctrine": doctrine,
                "check": mind_store.check(sid)}}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @app.get("/api/invocations/{sid}")
    def invocations(sid: str):
        rows = store.read_invocations(sid)
        return {"ok": True, "calls": len(rows), "invocations": rows}

    @app.post("/api/search/{sid}")
    async def search(sid: str, req: Request):
        question = str((await req.json()).get("question") or "").strip()
        if not question:
            return JSONResponse({"ok": False, "error": "empty question"},
                                status_code=400)
        s = mind_search.start(sid, question)
        final = mind_search.run_to_completion(sid, s["search_id"])
        return {"ok": True, "search": final,
                "citations": mind_search.citations(sid, s["search_id"])}

    # the turn: SSE of the desk-driven loop
    @app.post("/api/turn")
    async def turn(req: Request):
        body = await req.json()
        sid = str(body.get("session") or "").strip()
        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"ok": False, "error": "empty input"},
                                status_code=400)
        rec = store.get(sid)
        if rec is None:
            return JSONResponse({"ok": False, "error": "no such session"},
                                status_code=404)
        turn_id = uuid.uuid4().hex[:12]
        try:
            mind_store.create(sid)
        except Exception:  # noqa: BLE001
            pass
        # N6 durability: the percept lands BEFORE the stream starts
        try:
            mind_store.record_event(sid, ext_id=f"{sid}/{turn_id}/0",
                                    role="user", text=text)
        except Exception:  # noqa: BLE001
            pass
        try:
            session_memory.record(sid, [{"role": "user", "content": text}])
        except Exception:  # noqa: BLE001
            pass
        stop = _stop_event(sid)
        stop.clear()
        pointer: dict = {}
        # One model/adapter/grammar identity per stored turn.
        try:
            fingerprint = c1.result_fingerprint("desk_turn", sid)
        except Exception as exc:  # noqa: BLE001 - lane identity stays visible
            fingerprint = {"fingerprint": None, "error": str(exc)}
        pointer["model_fingerprint"] = fingerprint
        pointer["invocations"] = []
        invocations: list = []

        def gen():
            # the desk compiles first; a refusal is announced, never silent
            try:
                if long_context.should_use_long_context(text, _desk_window(),
                                                         mind_id=sid):
                    built = long_context.long_context_request(
                        sid, sid, text, window=_desk_window())
                    desk_note = "long " + built["desk"]["hash"][:12]
                    pointer["long_context_telemetry"] = built.get("telemetry")
                else:
                    built = desk_runtime.build_request(
                        sid, sid, text, window=_desk_window(), variant="B")
                    desk_note = built["desk"]["hash"][:14]
            except Exception as build_exc:  # noqa: BLE001 - loud fallback
                built = None
                desk_note = f"fallback: {type(build_exc).__name__}"
            yield "data: " + json.dumps(
                {"type": "notify", "level": "info",
                 "message": f"desk {desk_note}"}) + "\n\n"
            reply = []
            if built is not None:
                for ev in loop.run_turn(
                        sid, sid, text, session=sid,
                        window=_desk_window(), max_steps=config.MAX_STEPS,
                        stop=stop, memory_pointer=pointer):
                    if ev.get("type") == "text":
                        reply.append(ev.get("delta") or "")
                    yield "data: " + json.dumps(ev, default=str) + "\n\n"
                    if stop.is_set():
                        break
                text_out = "".join(reply).strip()
                if text_out:
                    final = {"role": "assistant", "content": text_out}
                    rec["messages"] = (rec.setdefault("messages", [])
                                       + [final])
                    try:
                        session_memory.record(sid, [final])
                    except Exception:  # noqa: BLE001
                        pass
                    rec["updated"] = __import__("time").time()
                    rec["model_fingerprint"] = fingerprint
                    if pointer.get("long_context_telemetry"):
                        rec["long_context_telemetry"] = pointer["long_context_telemetry"]
                    store.save(rec)
                    # the directive seam: parse + execute (verdicts render
                    # into the NEXT desk automatically)
                    try:
                        result = desk_runtime.process_reply(sid, text_out,
                                                            task_id=sid)
                        yield "data: " + json.dumps(
                            {"type": "directives", "result": result}) + "\n\n"
                    except Exception as exc:  # noqa: BLE001
                        yield "data: " + json.dumps(
                            {"type": "notify", "level": "warn",
                             "message": f"directives failed: "
                                        f"{type(exc).__name__}"}) + "\n\n"
            stored_rows = pointer.get("invocations") or invocations
            store.append_invocations(sid, stored_rows)
            _clear_stop(sid)
            yield "data: " + json.dumps(
                {"type": "turn_end", "session": sid}) + "\n\n"

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/cancel/{sid}")
    def cancel(sid: str):
        with _STOP_LOCK:
            ev = _STOP.get(sid)
        if ev is None:
            return {"ok": False, "error": "no active turn"}
        ev.set()
        return {"ok": True}

    @app.get("/api/bench/manifest")
    def bench_manifest():
        from . import bonsai_bench
        cases = bonsai_bench.build_suite(42)
        return {"ok": True, **bonsai_bench.manifest(cases)}

    return app


def _stop_event(sid: str) -> threading.Event:
    with _STOP_LOCK:
        ev = _STOP.get(sid)
        if ev is None:
            ev = threading.Event()
            _STOP[sid] = ev
        return ev


def _clear_stop(sid: str) -> None:
    with _STOP_LOCK:
        _STOP.pop(sid, None)


def _desk_window() -> int:
    return 16384


# uvicorn entry: bonsai.harness_app:app
app = build_app()
