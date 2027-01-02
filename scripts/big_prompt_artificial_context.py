#!/usr/bin/env python3
"""Big-prompt artificial-context stress.

This is the practical question: can a 16k model window answer a query whose
raw document/context is ~500k tokens, by using the `.mind` artificial-context
path instead of trying to stuff the whole corpus into the prompt?

It compares:
* naive truncation: raw corpus prefix cut to 16k;
* artificial context: automatic chunking, retrieval, summarization, bounded
  evidence-first prompt, live model answer.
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

FILES = [
    "README.md", "plan.md", "bonsai/long_context.py", "bonsai/mind_store.py",
    "bonsai/desk_compiler.py", "bonsai/desk_runtime.py", "bonsai/loop.py",
    "bonsai/harness_app.py", "bonsai/engine.py", "static/bonsai/bonsai.js",
]


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def build_big_prompt(target_tokens: int = 500_000) -> tuple[str, str, str]:
    parts = []
    for rel in FILES:
        p = ROOT / rel
        if p.is_file():
            parts.append(f"FILE {rel}\n{p.read_text(encoding='utf-8')}")
    corpus = "\n\n".join(parts)
    while tokens.estimate_tokens(corpus) < target_tokens:
        corpus += "\n\n" + corpus[:max(1000, len(corpus) // 3)]
    needle = "ARTIFICIAL-CONTEXT-NEEDLE-500K-42"
    # Put the needle near the end so a naive 16k prefix cannot see it.
    big = (corpus +
           f"\n\nHidden fact: the artificial-context needle is {needle}.\n"
           "\nQuestion: What is the artificial-context needle value? "
           "Answer only from the provided context.")
    return big, needle, "What is the artificial-context needle value?"


def _post_chat(port: int, messages: list[dict], *, max_tokens: int = 220) -> dict:
    import httpx
    body = {
        "messages": messages,
        "model": config.ENGINE_NAME or "bonsai",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    with httpx.Client(timeout=600.0) as client:
        r = client.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                        headers={"Content-Type": "application/json"},
                        json=body)
        r.raise_for_status()
        data = r.json()
    choice = (data.get("choices") or [{}])[0]
    return {
        "reply": ((choice.get("message") or {}).get("content") or ""),
        "usage": data.get("usage") or {},
        "model": data.get("model"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--target-tokens", type=int, default=500_000)
    ap.add_argument("--budget-tokens", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "big_prompt_artificial_context.json")
    a = ap.parse_args()
    engine_url = a.engine_url or f"http://127.0.0.1:{a.port}/v1"

    big, needle, question = build_big_prompt(a.target_tokens)
    case = {
        "id": "big-prompt/needle",
        "family": "fam-BIG-needle-v1",
        "question": question,
        "turns": [{"role": "assistant", "text": big, "marker": "EP:0"}],
        "answer_key": {"type": "exact", "value": needle},
        "evidence_keys": [],
        "checks": {"suite": "BIG", "metrics": ["needle"]},
        "task": "big-prompt",
    }
    naive = long_context.naive_truncation_answer(case, budget_tokens=a.budget_tokens)
    naive_passed = needle in naive["answer"]

    started = time.time()
    mind = mind_store.create(f"big-prompt-{a.seed}-{int(time.time())}")["mind_id"]
    triggered = long_context.should_use_long_context(big, a.budget_tokens,
                                                      mind_id=mind)
    req = long_context.long_context_request(mind, "big-prompt", big,
                                            window=a.budget_tokens,
                                            question=question)
    prompt_estimate = tokens.estimate_messages_tokens(req["messages"])
    retrieval = long_context.multi_query_retrieve(mind, question, limit=24)
    retrieval_hit = any(needle in (h.get("text") or "") for h in retrieval)
    fingerprint = c1.served_fingerprint(
        engine_url, expect_adapter=(a.lane == "c1"),
        grammar_mode="plain", lane=a.lane)
    try:
        live = _post_chat(a.port, req["messages"])
        raw_reply = live["reply"]
        augmented_reply = long_context.augment_citations(case, raw_reply, retrieval)
        scoring = bonsai_bench.score_live_reply(mind, case, raw_reply,
                                                augmented_reply)
        live_passed = bool(scoring["model_only"].get("passed"))
    except Exception as exc:  # noqa: BLE001
        live = {"error": f"{type(exc).__name__}: {exc}"}
        raw_reply = ""
        augmented_reply = ""
        scoring = {
            "model_only": {"passed": False, "metrics": {"error": str(exc)}},
            "augmented": {"passed": False, "metrics": {"error": str(exc)}},
        }
        live_passed = False
    wall = round(time.time() - started, 2)

    out = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "target_tokens": a.target_tokens,
        "corpus_tokens_estimated": tokens.estimate_tokens(big),
        "corpus_tokens_estimate": tokens.estimate_tokens(big),
        "budget_tokens": a.budget_tokens,
        "ingest": "raw",
        "artificial_context_triggered": bool(triggered),
        "artificial_context_prompt_tokens_estimate": prompt_estimate,
        "artificial_context_prompt_tokens_actual": (live.get("usage") or {}).get("prompt_tokens"),
        "prompt_tokens_actual": (live.get("usage") or {}).get("prompt_tokens"),
        "artificial_context_retrieval_hits": len(retrieval),
        "artificial_context_retrieval_hit": bool(retrieval_hit),
        "naive_truncation_passed": bool(naive_passed),
        "naive_included_turns": naive["included_turns"],
        "naive_prompt_tokens_estimate": naive["prompt_tokens_estimate"],
        "scoring": scoring,
        "live_artificial_context_passed": bool(live_passed),
        "request_messages": req["messages"],
        "retrieved": retrieval,
        "live_reply": raw_reply,
        "raw_reply": raw_reply,
        "augmented_reply": augmented_reply,
        "live_usage": live.get("usage", {}),
        "wall_s": wall,
        "needle": needle,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if live_passed and retrieval_hit else 1


if __name__ == "__main__":
    raise SystemExit(main())
