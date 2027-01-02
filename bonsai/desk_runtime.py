"""The desk runtime (the last integration seam, plan §13 "Desk-only operation
is the default Bonsai path"): a Bonsai turn composed from a COMPILED DESK
instead of the legacy capsule, with the model's directive output processed
back through the pipeline and surfaced in the NEXT desk.

The seam, exactly:

1. `build_request` — compile a desk from `.mind` + the percept; the request
   is `[desk-as-system, percept-as-user]` (variant B) or
   `[desk-incl-PERCEPT-as-system]` (variant A). `memory=False` and `chat=False`
   drive the turn loop, so the loop never replays anything beyond this
   turn's own rows (the Rung-1 meter measures exactly that).
2. the turn runs through `agent.run_turn` unchanged — streaming, tool
   dispatch, cancellation, salvage and accounting are the loop's job.
3. `process_reply` — the FINAL reply is parsed for `[DIRECTIVES]`/`[DELTA]`
   blocks; each accepted directive is executed bounded (FOCUS resolves real
   refs; PERIPHERY lists stubs; ASK answers land in SCRATCH as
   `ASK-ANSWER <id> …`; WAKE is denied) and every delta goes through
   `commit_parsed_delta`, whose verdicts + conflicts the NEXT desk renders
   automatically (§4 feedback, no extra state).
4. FOCUS/PERIPHERY results persist as pending expansions (`desk.expansions`
   scratch ref list) that the compiler resolves at the head of
   EXPANDED_MEMORY next compile — the model's paging request is honoured
   under the same budget law as everything else.

Failure posture: any compile failure raises `DeskOverflow` upward — the
caller falls back to the legacy capsule path and says so (never a silent
desk-substituted-for-capsule swap).
"""

from __future__ import annotations

import json
import re

from . import c1 as c1_lane, desk_compiler, mind_store
from .desk_directives import commit_parsed_delta, expand_periphery, \
    expand_ref, parse_reply, parse_reply as _parse_reply_once
from .lazy_protocol import reassemble as _reassemble_tail


# ── request assembly ────────────────────────────────────────────────────────
def build_request(mind_id: str, task_id: str, percept: str, *,
                  phase: str = "DELIBERATE",
                  model_profile: str = "ternary-bonsai-27b",
                  window: int, tools=None, variant: str | None = None,
                  mode: str | None = None,
                  working_set_k: int | None = None) -> dict:
    """Compile the desk and shape the request messages for `agent.run_turn`.

    Returns {"messages", "desk", "fallback": None}. Raises DeskOverflow when
    the desk cannot fit the window: the caller's contract is to fall back to
    the legacy briefing and surface a notify event, never to trim silently.
    """
    paged = pending_expansions(mind_id)
    desk = desk_compiler.compile_desk(
        mind_id, task_id, percept, phase, model_profile, window,
        tool_schemas=tools, variant=variant, paged=paged, mode=mode,
        working_set_k=working_set_k)
    messages = [{"role": "system", "content": desk["rendered"]}]
    if desk.get("user_message"):
        messages.append({"role": "user", "content": desk["user_message"]})
    # the queue is CONSUMED: this desk honoured the request; a later FOCUS
    # re-queues it (same bounded rule)
    if paged:
        mind_store.scratch_set(mind_id, _PENDING_KEY, "[]")
    return {"messages": messages, "desk": desk, "fallback": None,
            "paged": paged}


# ── pending expansions: the model's paging requests, honoured next desk ────
_PENDING_KEY = "desk.expansions"
_MAX_PENDING = 5


def add_pending_expansion(mind_id: str, ref: str, depth: str = "full") -> dict:
    """Queue one paging request for the next desk's EXPANDED_MEMORY."""
    with mind_store._Conn(mind_id) as con:
        row = con.execute("SELECT value FROM scratch WHERE key=?",
                          (_PENDING_KEY,)).fetchone()
        try:
            pending = json.loads(row["value"] or "[]") if row else []
        except json.JSONDecodeError:
            pending = []
        pending = [(r, d) for r, d in pending if r != ref]
        pending.append([ref, depth])
        pending = pending[-_MAX_PENDING:]
        mind_store.scratch_set(mind_id, _PENDING_KEY,
                               json.dumps(pending, ensure_ascii=False))
    return {"ok": True, "refs": pending}


def pending_expansions(mind_id: str) -> list:
    """(ref, depth) pairs the model paged for, most recent last."""
    import json as _json
    raw = mind_store.scratch_all(mind_id, drop_expired=False).get(
        _PENDING_KEY, "")
    try:
        return [[r, d] for r, d in _json.loads(raw or "[]")]
    except (ValueError, SyntaxError):
        return []


# ── directive execution (bounded; verdicts render into the next desk) ──────
_ASK_MAX = 6
_STALE_DELTA_REPAIR_KEY = "desk.stale_delta"
_UPPERCASE_KEY_REPAIR_KEY = "desk.uppercase_keys"


def _lowercase_slug_key(raw: str) -> str:
    """The exact §1 lowercase slug for a model-proposed key."""
    raw = str(raw or "").strip()
    return re.sub(r"[^a-z0-9]+", "-", raw.lower()).replace("_", "-")\
        .replace(".", "-").strip("-")


def normalize_key_case(parsed) -> list[dict]:
    """Apply the exact lowercase-key repair once, with an audit row.

    The contract's closed grammar is not loosened. This is an audited
    deterministic repair for the one class C1 actually produced live:
    entity names copied verbatim into keys ("Lumen" -> "lumen"). Duplicate
    normalized keys are still rejected later.
    """
    # The parser owns the deterministic key-case repair and counts it as a
    # strict parse violation. The desk lane surfaces and audits it before the
    # commit lands so it can never be mistaken for a silent grammar fix.
    return list(getattr(parsed, "key_repairs", []) or [])


def schedule_key_repair(mind_id: str, repairs: list[dict]) -> dict:
    """Report a key-case repair in SCRATCH when the model used an entity key.

    The result is kept visible; the commit itself is the audited repair.
    """
    if not repairs:
        return {"ok": False, "changed": 0}
    items = "; ".join(
        f"{r['original_key']}→{r['normalized_key']}" for r in repairs)
    instruction = (f"use lowercase key slugs for any model-proposed key; the "
                   f"accepted deterministic repairs were: {items}")
    mind_store.scratch_set(mind_id, _UPPERCASE_KEY_REPAIR_KEY, instruction)
    return {"ok": True, "changed": len(repairs), "instruction": instruction}


def schedule_stale_repair(mind_id: str, parsed, rejection: dict,
                          state_revision: int) -> dict:
    """Persist an actionable recovery instruction after a stale delta.

    Recovery is not a silent rebase. The original proposal is never applied;
    the next desk sees the current revision and the model must re-propose
    against it while reusing its own ops/evidence. This turns a counted
    contract violation into a bounded recovery path.
    """
    if not isinstance(rejection, dict) or \
            rejection.get("reason") != "stale_revision":
        return {"ok": False, "reason": rejection.get("reason")}
    delta = parsed.delta if parsed.delta is not None else {}
    current = mind_store.revision(mind_id)
    rid = rejection.get("reject_id") or rejection.get("detail") or "unnumbered"
    instruction = (f"re-propose the rejected delta {rid} with "
                   f"base_revision={current}; reuse the same ops and evidence "
                   "from the [DELTA] body, and do not use a body-text "
                   "revision.")
    mind_store.scratch_set(mind_id, _STALE_DELTA_REPAIR_KEY, instruction)
    return {
        "ok": True,
        "reject_id": rid,
        "attempted_base_revision": int(
            delta.get("base_revision", state_revision)
            if isinstance(delta, dict) else state_revision),
        "base_revision": current,
        "ops_count": len(delta.get("ops") or []),
        "evidence_count": len(delta.get("evidence") or []),
        "instruction": instruction,
    }


def process_reply(mind_id: str, reply: str, *, task_id: str = "",
                  state_revision: int) -> dict:
    """Parse the final reply and execute its directives + delta.

    Returns {directives, delta, expansions, ask_answers, parse,
    stale_repair, key_repair, model_fingerprint}. Nothing executes as raw
    text (§2.2). `state_revision` is the revision the reply was compiled
    against; callers that intentionally mean "current state" must pass
    `mind_store.revision(mind_id)` explicitly.
    """
    parse_reply_text = _reassemble_tail(reply)
    state_revision = int(state_revision)
    parsed = _parse_reply_once(parse_reply_text,
                               state_revision=state_revision)
    parsed.wire_reply = parse_reply_text
    key_repair_rows = normalize_key_case(parsed)
    results: list[dict] = []
    ask_answers: list[dict] = []
    expansions: list[dict] = []
    for i, d in enumerate(parsed.directives):
        row = {"n": i, "verb": d["verb"], "ok": False}
        if d.get("verdict") == "denied":
            row.update({"ok": True, "denied": True,
                        "reason": d.get("reason")})
        elif d["verb"] == "FOCUS" or d["verb"] == "DISMISS":
            depth = d.get("depth", "full")
            block, tier, avail = expand_ref(mind_id, d.get("ref", ""), depth)
            row.update({"ok": avail or block.startswith("STUBS-UNAVAILABLE"),
                        "available": avail, "block": block if avail else "",
                        "denied": block.startswith("FOCUS-DENIED"),
                        "denied_ref": block if block.startswith("FOCUS-DENIED") else ""})
            if avail and d["verb"] == "FOCUS":
                add_pending_expansion(mind_id, d["ref"], depth)
                expansions.append({"ref": d["ref"], "depth": depth})
        elif d["verb"] == "PERIPHERY":
            stubs = expand_periphery(mind_id, d.get("filter", ""),
                                     depth=d.get("depth", "stub"))
            row.update({"ok": True, "stubs": stubs})
            # a PERIPHERY request is a paging request for the matching refs
            for stub in stubs[:_MAX_PENDING]:
                ref = stub.split()[1] if stub.startswith("STUB ") else ""
                if ref:
                    add_pending_expansion(mind_id, ref, d.get("depth", "stub"))
                    expansions.append({"ref": ref,
                                       "depth": d.get("depth", "stub")})
        elif d["verb"] == "ASK":
            answer = _answer_ask(mind_id, d.get("query", ""))
            aid = f"ask-{i:X}"
            mind_store.scratch_set(mind_id, f"ask.{aid}", answer[:500])
            ask_answers.append({"id": aid, "query": d.get("query"),
                                "answer": answer})
            row.update({"ok": True, "answer_id": aid, "answer": answer})
        elif d["verb"] in ("SAVE", "PIN"):
            # Grammar-checked proposals go through the same pipeline as delta
            # ops. The base revision is the one captured when the desk was
            # compiled, not a fresh execution-time rebase.
            op = {"op": "save" if d["verb"] == "SAVE" else "pin", "key": d["key"]}
            if d["verb"] == "SAVE":
                op.update({"tier": d.get("tier"), "body": d.get("body", "")})
            else:
                op.update({"kind": d.get("kind"), "value": d.get("value", "")})
            evidence = parsed.delta.get("evidence") if parsed.delta else []
            commit_id = mind_store.new_id("d")
            current = mind_store.revision(mind_id)
            if int(state_revision) != int(current):
                detail = (f"{d['verb']} {d['key']} was compiled against "
                          f"revision {state_revision}, current revision is {current}")
                mind_store.record_rejection(
                    mind_id, reject_id=commit_id, reason="stale_revision",
                    detail=detail, delta={"ops": [op],
                                          "evidence": evidence or []},
                    base_revision=state_revision,
                    proposed_by=proposed_by_for(d, task_id))
                instruction = (f"re-propose the rejected {d['verb']} "
                               f"{d['key']} with base_revision={current}; "
                               "reuse the same body/value and evidence, and do "
                               "not assume the stale proposal landed.")
                mind_store.scratch_set(mind_id, _STALE_DELTA_REPAIR_KEY,
                                       instruction)
                row.update({"ok": False, "verdict": "rejected",
                            "reason": "stale_revision", "detail": detail,
                            "repair": instruction})
                results.append(row)
                continue
            delta_res = mind_store.apply_commit(
                mind_id, commit_id=commit_id,
                delta={"ops": [op], "evidence": evidence or []},
                base_revision=state_revision,
                proposed_by=proposed_by_for(d, task_id))
            row.update({"ok": bool(delta_res.get("ok")),
                        "verdict": delta_res.get("verdict"),
                        "reason": delta_res.get("reason")})
        results.append(row)

    delta_res = commit_parsed_delta(
        mind_id, parsed,
        proposed_by="model:" + (task_id or "turn"))
    stale_repair = schedule_stale_repair(
        mind_id, parsed, delta_res, state_revision)
    key_repair = schedule_key_repair(mind_id, key_repair_rows)
    model_fingerprint = c1_lane.result_fingerprint(
        "directive_reply", mind_id)
    return {"directives": results, "delta": delta_res,
            "expansions": expansions, "ask_answers": ask_answers,
            "parse": parsed.summary(), "stale_repair": stale_repair,
            "key_repair": key_repair,
            "model_fingerprint": model_fingerprint}


def proposed_by_for(d: dict, task_id: str) -> str:
    verb = d.get("verb") or "directive"
    return f"model:{verb}:{task_id or 'turn'}"


def _answer_ask(mind_id: str, query: str) -> str:
    """The deterministic answer surface for ASK (§4: answers land in SCRATCH
    as `ASK-ANSWER` lines): the top lexical findings, each with its citation.
    """
    if not query.strip():
        return "empty query; nothing to answer"
    hits = mind_store.memory_search(mind_id, query, limit=3, pool=200)
    if not hits:
        stubs = expand_periphery(mind_id, f"query={query}", depth="stub",
                                 limit=3)
        if stubs:
            return " | ".join(s[:110] for s in stubs)
        return "not stated; no memory matches this query"
    return " | ".join(f"[{h['source_event'] or 'unknown'}] {h['text'][:80]}"
                      for h in hits)
