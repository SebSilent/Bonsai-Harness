#!/usr/bin/env python3
"""Cold-start resume from `.mind` only.

Prepare writes a 100-turn session and exits. Answer starts a fresh process,
loads only the `.mind` database from disk, compiles an artificial-context
request, asks the served engine, and grades the reply.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, c1, config, long_context, mind_store, tokens  # noqa: E402

DEFAULT_SEED = 20270106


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


def _case(seed: int) -> dict:
    case = bonsai_bench.n1_needle(seed, facts=6, filler_turns=94,
                                  index=0, scale_hint=18)
    case["corpus_tokens_estimate"] = tokens.estimate_tokens(
        " ".join(t.get("text", "") for t in case["turns"]))
    return case


def prepare(args) -> dict:
    config.HOME = Path(args.home)
    mind_store.create(args.mind)
    case = _case(args.seed)
    ingest = bonsai_bench.ingest_case(args.mind, case, mode="raw")
    return {
        "phase": "prepare",
        "seed": args.seed,
        "git_commit": _git_commit(),
        "mind": args.mind,
        "case": case["id"],
        "turns": len(case["turns"]),
        "ingest": ingest,
        "events": mind_store.event_count(args.mind),
        "corpus_tokens_estimate": case["corpus_tokens_estimate"],
    }


def answer(args) -> dict:
    config.HOME = Path(args.home)
    mind_store.create(args.mind)
    case = _case(args.seed)
    # Ask about the first recorded fact, near the front of the 100-turn archive.
    first_fact = next((t for t in case["turns"] if t.get("facts")), case["turns"][0])
    fact = (first_fact.get("facts") or [{}])[0]
    question = (f"Without loading any history, what is the exact pin value for "
                f"{fact.get('name')}, and which episode recorded it? "
                f"Cite the EP marker.")
    req = long_context.long_context_request(
        args.mind, case["id"], "\n".join(
            f"[{t.get('marker')}] {t.get('text')}" for t in case["turns"]
        ) + "\n\n" + question,
        window=args.window, question=question, limit=24)
    fp = c1.served_fingerprint(args.engine_url, expect_adapter=args.lane == "c1",
                               grammar_mode="plain", lane=args.lane)
    out = _post_chat(args.engine_url, req["messages"])
    scored_case = dict(case)
    scored_case["answer_key"] = {"type": "exact_with_citation",
                                 "value": fact.get("value"),
                                 "citation": first_fact.get("marker")}
    scored_case["evidence_keys"] = [first_fact.get("marker")]
    scored = bonsai_bench.evaluate(args.mind, scored_case, out["reply"])
    return {
        "phase": "answer",
        "seed": args.seed,
        "git_commit": _git_commit(),
        "engine_url": args.engine_url,
        "model_fingerprint": fp,
        "mind": args.mind,
        "case": case["id"],
        "question": question,
        "target_name": fact.get("name"),
        "target_value": fact.get("value"),
        "target_marker": first_fact.get("marker"),
        "prompt_tokens_estimate": tokens.estimate_messages_tokens(req["messages"]),
        "usage": out["usage"],
        "reply": out["reply"],
        "model": out.get("model"),
        "passed": bool(scored.get("passed")),
        "metrics": scored.get("metrics", {}),
        "events": mind_store.event_count(args.mind),
        "kill_criterion": "passed is true after a fresh process cold start",
        "verdict": "kept" if scored.get("passed") else "killed",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prepare", "answer"], required=True)
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "cold_start_home"))
    ap.add_argument("--mind", default="cold-start-resume")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="base")
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "cold_start_resume.json")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    row = prepare(a) if a.phase == "prepare" else answer(a)
    existing = {}
    if a.out.is_file():
        try:
            existing = json.loads(a.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[row["phase"]] = row
    existing["generated"] = int(time.time())
    existing["seed"] = a.seed
    existing["git_commit"] = _git_commit()
    existing["verdict"] = row.get("verdict", existing.get("verdict", "prepared"))
    a.out.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps(row, indent=2, sort_keys=True))
    return 0 if a.phase == "prepare" or row.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
