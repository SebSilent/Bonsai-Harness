#!/usr/bin/env python3
"""Cross-model transfer through durable `.mind` state.

Phase A runs on one served engine and records its result into `.mind`.
Phase B runs on a different served engine, compiles a new desk from the same
`.mind`, and answers the final task. The model endpoints do not share
in-memory state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import (bonsai_bench, c1, config, desk_runtime, long_context,
                    mind_store, tokens)  # noqa: E402

DEFAULT_SEED = 20270105


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _post_chat(engine_url: str, messages: list[dict], *, max_tokens: int = 180) -> dict:
    import httpx
    body = {
        "messages": messages,
        "model": config.ENGINE_NAME or "bonsai",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    with httpx.Client(timeout=600.0) as client:
        r = client.post(f"{engine_url.rstrip('/')}/chat/completions",
                        headers={"Content-Type": "application/json"}, json=body)
        r.raise_for_status()
        data = r.json()
    choice = (data.get("choices") or [{}])[0]
    return {
        "reply": ((choice.get("message") or {}).get("content") or ""),
        "usage": data.get("usage") or {},
        "model": data.get("model"),
    }


def _build_case(seed: int) -> dict:
    case = bonsai_bench.n1_needle(seed, facts=4, filler_turns=24,
                                  index=0, scale_hint=12)
    case["corpus_tokens_estimate"] = tokens.estimate_tokens(
        " ".join(t.get("text", "") for t in case["turns"]))
    return case


def _desk_request(mind: str, case: dict, question: str, window: int) -> dict:
    oversized_text = "\n".join(
        f"[{t.get('marker')}] {t.get('text')}" for t in case["turns"]
    ) + "\n\n" + question
    return long_context.long_context_request(
        mind, case["id"], oversized_text, window=window,
        question=question, limit=24)


def phase_a(args) -> dict:
    config.HOME = Path(args.home)
    mind_store.create(args.mind)
    case = _build_case(args.seed)
    bonsai_bench.ingest_case(args.mind, case, mode="pre-distilled")
    first_fact_turn = next((t for t in case["turns"] if t.get("facts")), None)
    first_name = ((first_fact_turn or {}).get("facts") or [{}])[0].get("name", "")
    question = (f"State the recorded pin name and value for {first_name}. "
                "Cite the EP marker.")
    built = _desk_request(args.mind, case, question, args.window)
    fp = c1.served_fingerprint(args.engine_url, expect_adapter=args.lane == "c1",
                               grammar_mode="plain", lane=f"engine-a:{args.lane}")
    out = _post_chat(args.engine_url, built["messages"])
    mind_store.record_event(
        args.mind, ext_id=f"{args.task}/engine-a", role="assistant",
        text=out["reply"])
    return {
        "phase": "A",
        "engine_url": args.engine_url,
        "model_fingerprint": fp,
        "case": case["id"],
        "question": question,
        "prompt_tokens_estimate": tokens.estimate_messages_tokens(built["messages"]),
        "usage": out["usage"],
        "reply": out["reply"],
        "model": out.get("model"),
        "desk_hash": built["desk"]["hash"],
        "revision": mind_store.revision(args.mind),
        "events": mind_store.event_count(args.mind),
    }


def phase_b(args) -> dict:
    config.HOME = Path(args.home)
    mind_store.create(args.mind)
    case = _build_case(args.seed)
    question = case["question"]
    built = _desk_request(args.mind, case, question, args.window)
    fp = c1.served_fingerprint(args.engine_url, expect_adapter=args.lane == "c1",
                               grammar_mode="plain", lane=f"engine-b:{args.lane}")
    out = _post_chat(args.engine_url, built["messages"])
    scored = bonsai_bench.evaluate(args.mind, case, out["reply"])
    with mind_store._Conn(args.mind) as con:
        a_row = con.execute("SELECT text FROM events WHERE ext_id=?",
                            (f"{args.task}/engine-a",)).fetchone()
    return {
        "phase": "B",
        "engine_url": args.engine_url,
        "model_fingerprint": fp,
        "case": case["id"],
        "question": question,
        "prompt_tokens_estimate": tokens.estimate_messages_tokens(built["messages"]),
        "usage": out["usage"],
        "reply": out["reply"],
        "model": out.get("model"),
        "desk_hash": built["desk"]["hash"],
        "revision": mind_store.revision(args.mind),
        "events": mind_store.event_count(args.mind),
        "engine_a_event_present": bool(a_row),
        "engine_a_reply": (a_row["text"] if a_row else ""),
        "passed": bool(scored.get("passed")),
        "metrics": scored.get("metrics", {}),
        "answer_key": case["answer_key"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a", "b", "report"], required=True)
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "cross_model_home"))
    ap.add_argument("--mind", default="cross-model-transfer")
    ap.add_argument("--task", default="transfer-1")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="base")
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "cross_model_transfer.json")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if a.out.is_file():
        try:
            existing = json.loads(a.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    if a.phase == "a":
        row = phase_a(a)
        existing["phase_a"] = row
        existing.update({"generated": int(time.time()), "seed": a.seed,
                         "git_commit": _git_commit(), "mind": a.mind,
                         "task": a.task, "window": a.window})
        a.out.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0
    if a.phase == "b":
        row = phase_b(a)
        existing["phase_b"] = row
        existing.update({"generated": int(time.time()), "seed": a.seed,
                         "git_commit": _git_commit(), "mind": a.mind,
                         "task": a.task, "window": a.window})
        a.out.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0 if row.get("passed") else 1
    verdict = bool(existing.get("phase_b", {}).get("passed") and
                   existing.get("phase_b", {}).get("engine_a_event_present"))
    report = {
        "generated": int(time.time()),
        "seed": existing.get("seed", a.seed),
        "git_commit": _git_commit(),
        "verdict": "kept" if verdict else "killed",
        "kill_criterion": "phase_b.passed and phase_b.engine_a_event_present",
        "phase_a": existing.get("phase_a", {}),
        "phase_b": existing.get("phase_b", {}),
    }
    a.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
