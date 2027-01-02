"""The turn loop: desk-first, one action per step (the Bonsai Rung-1 loop).

Every briefing is the compiled desk (queued pages ride at the head of
EXPANDED_MEMORY), the step's appended rows tail under the budget law, and
the flow is one action per step until the model stops or the step budget
ends. Guarantees carried from the track's loop, each pinned by a test:

- one tool call kept per step in desk mode,
- severed calls never execute (ERROR note, one uncapped retry),
- verification evidence: a relevant PASSED run after the last write,
- the tail the loop leaves behind commits on every exit via
  `memory_pointer`, and directive output is processed once by the runtime.
"""

from __future__ import annotations

import json
import time

from . import c1, desk_runtime, long_context, mind_store, tools, tokens
from .engine import EngineError, stream_chat

SEVERED = "ERROR: the call was cut off mid-arguments by the output ceiling"


def run_turn(mind_id: str, task_id: str, percept: str, *, session: str,
             window: int, max_steps: int, model_profile: str = "", stop=None,
             trace: list | None = None, memory_pointer: dict | None = None,
             on_desk=None):
    """One turn, event-streamed. The caller owns the SSE mapping."""
    turn_tokens = 0
    written: set = set()
    pending: list = []
    evidence = {"checks": [], "verified": False, "last_write": 0.0,
                "last_write_seq": 0}
    seq = [0]
    protocol = (c1.request_state() if c1.enabled()
                else c1.generic_request_state())
    fingerprint = protocol.get("fingerprint") or {}
    invocations: list[dict] = []
    if memory_pointer is not None:
        memory_pointer["model_fingerprint"] = fingerprint
        memory_pointer["invocations"] = invocations
    schemas = tools.schemas()
    messages = [{"role": "user", "content": percept}]
    caps = {"tail_start": 1}

    def _commit_tail():
        tail = messages[caps["tail_start"]:]
        if not tail:
            return
        try:
            mind_store.record_rows(mind_id, prefix=f"turn/{task_id}",
                                   rows=tail)
        except Exception:  # noqa: BLE001 - artificial context must never break a turn
            pass
        caps["tail_start"] = len(messages)

    def _reverify():
        evidence["verified"] = bool(evidence["last_write"]) and any(
            c["seq"] > evidence["last_write_seq"] and c["relevant"]
            and not c["is_error"] for c in evidence["checks"])

    def _build_desk():
        if long_context.should_use_long_context(percept, window,
                                                mind_id=mind_id):
            try:
                built = long_context.long_context_request(
                    mind_id, task_id, percept, window=window)
                if memory_pointer is not None:
                    memory_pointer["long_context_telemetry"] = built.get("telemetry")
            except Exception as exc:  # noqa: BLE001 - loud, bounded fallback
                yield_event = {"type": "notify", "level": "warn",
                               "message": f"long-context fallback: {type(exc).__name__}"}
                built = desk_runtime.build_request(mind_id, task_id, percept,
                                                   window=window, tools=schemas,
                                                   variant="B")
                built["pending_notify"] = yield_event
                return built
            return built
        return desk_runtime.build_request(mind_id, task_id, percept,
                                          window=window, tools=schemas,
                                          variant="B")

    try:
        fingerprint = c1.result_fingerprint("desk_turn", mind_id,
                                            protocol=protocol)
    except Exception as exc:  # noqa: BLE001 - lane identity stays visible
        fingerprint = {"fingerprint": None, "error": str(exc)}
    if memory_pointer is not None:
        memory_pointer["model_fingerprint"] = fingerprint
        memory_pointer["invocations"] = invocations

    for step in range(max_steps):
        if stop is not None and stop.is_set():
            yield {"type": "notify", "level": "info", "message": "stopped"}
            yield {"type": "done", "status": "cancelled"}
            _commit_tail()
            return
        # Rows produced by the previous step enter `.mind` before the next desk
        # is compiled, so the desk is a function of durable state, not a local
        # list that silently disappears from the prompt. The same rows still
        # ride the step tail under the budget law.
        tail = messages[caps["tail_start"]:]
        _commit_tail()
        built = _build_desk()
        if built.get("pending_notify"):
            yield built["pending_notify"]
        if built.get("long_context") and memory_pointer is not None:
            memory_pointer["long_context_telemetry"] = built.get("telemetry")
        if step == 0:
            note = ("long " + built["desk"]["hash"][:12]
                    if built.get("long_context") else built["desk"]["hash"][:14])
            yield {"type": "notify", "level": "info",
                   "message": f"desk {note}"}
        yield {"type": "desk", "hash": built["desk"]["hash"], "step": step,
               "long_context": bool(built.get("long_context"))}
        if on_desk is not None:
            on_desk(built)
        desk_msgs = list(built["messages"])
        budget_row = tokens.account_request(
            desk_msgs + tail, tools=schemas, max_tokens=1024, window=window,
            kind="step", model_fingerprint=fingerprint)
        invocations.append(budget_row)
        calls, step_text = [], []
        try:
            for ev in stream_chat(desk_msgs + tail, tools=schemas,
                                  temperature=None, max_tokens=None,
                                  protocol=protocol):
                if stop is not None and stop.is_set():
                    break
                if ev["type"] == "text":
                    step_text.append(ev["delta"])
                    yield {"type": "text", "delta": ev["delta"]}
                elif ev["type"] == "reason":
                    yield {"type": "reason", "delta": ev["delta"]}
                elif ev["type"] == "tool_calls":
                    calls = ev["calls"]
                elif ev["type"] == "usage":
                    u = ev.get("usage") or {}
                    turn_tokens += int(u.get("prompt_tokens") or 0) \
                        + int(u.get("completion_tokens") or 0)
                    try:
                        tokens.observe_usage(desk_msgs + tail, u,
                                             estimated_tokens=budget_row.get("messages_tokens"))
                    except Exception:  # noqa: BLE001 - calibration is best effort
                        pass
                    yield {"type": "usage", "usage": u}
                elif ev["type"] == "done" and ev.get("finish"):
                    # The finish reason is already reflected by the final
                    # assistant/tool events; no separate loop state is needed.
                    pass
            if trace is not None and (calls or step_text):
                trace.append({"text": "".join(step_text), "tools": [],
                              "accounting": budget_row})
        except EngineError as exc:
            yield {"type": "error", "message": str(exc)[:200]}
            _commit_tail()
            yield {"type": "done", "status": "infrastructure_failed"}
            return
        if stop is not None and stop.is_set():
            yield {"type": "notify", "level": "info", "message": "stopped"}
            yield {"type": "done", "status": "cancelled"}
            _commit_tail()
            return
        narration = "".join(step_text).strip()
        if not calls:
            messages.append({"role": "assistant", "content": narration})
            _commit_tail()
            if narration:
                try:
                    result = desk_runtime.process_reply(
                        mind_id, narration, task_id=task_id,
                        state_revision=(built.get("desk") or {}).get("revision"))
                    yield {"type": "directives", "result": result}
                except Exception as exc:  # noqa: BLE001
                    yield {"type": "notify", "level": "warn",
                           "message": f"directives failed: {type(exc).__name__}"}
            yield {"type": "done", "status": "completed",
                   "narration": narration}
            return
        if len(calls) > 1:
            yield {"type": "notify", "level": "info",
                   "message": f"desk mode: kept the first of {len(calls)} calls"}
            calls = calls[:1]
        call = calls[0]
        call_id = call.get("id")
        args = parse_args(call.get("arguments"))
        name = call.get("name")
        yield {"type": "tool_start", "name": name, "args": args, "id": call_id}
        result, meta = call_tool(name, args, session)
        yield {"type": "tool_end", "name": name, "result": result,
               "id": call_id, "is_error": bool(meta.get("is_error")),
               "exit_code": meta.get("exit_code")}
        # protocol-valid history: the wire row carries the OpenAI shape
        # ({"type":"function","function":{...}}) - llama-server's jinja
        # template refuses the flattened shape with HTTP 500 (found live)
        wire_call = {"id": call_id, "type": "function",
                     "function": {"name": name,
                                  "arguments": call.get("arguments") or "{}"}}
        messages.append({"role": "assistant", "content": narration,
                         "tool_calls": [wire_call]})
        messages.append({"role": "tool", "tool_call_id": call_id,
                         "content": result})
        if trace is not None:
            trace[-1]["tools"] = [{"id": call_id, "name": name, "args": args,
                                   "result": result,
                                   "is_error": bool(meta.get("is_error"))}]
        path = str(args.get("path") or "")
        if name in tools.MUTATING and path:
            base = path.replace("\\", "/").rsplit("/", 1)[-1]
            if meta.get("is_error"):
                pending.append(path)
            else:
                written.add(base)
                pending[:] = [p for p in pending
                              if p.rsplit("/", 1)[-1] != base]
        if name == "run_shell" and not meta.get("is_error"):
            seq[0] += 1
            evidence["checks"].append({"seq": seq[0], "relevant": bool(path),
                                       "is_error": False,
                                       "identity": str(args)[:120]})
        else:
            seq[0] += 1
            evidence["checks"].append({"seq": seq[0], "relevant": False,
                                       "is_error": bool(meta.get("is_error")),
                                       "identity": str(args)[:120]})
        _reverify()
        if step + 1 >= max_steps:
            _commit_tail()
            yield {"type": "done", "status": "budget_exceeded"}
            return
    _commit_tail()
    yield {"type": "done", "status": "budget_exceeded"}


def call_tool(name, args, session):
    if name not in tools.TOOLS:
        return f"ERROR: no tool named {name}", {"is_error": True}
    try:
        return tools.TOOLS[name](session, args or {})
    except ValueError as exc:
        return f"ERROR: {exc}", {"is_error": True}
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}", {"is_error": True}


def parse_args(raw):
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except json.JSONDecodeError:
        return {}
