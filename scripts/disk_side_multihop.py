#!/usr/bin/env python3
"""E1 disk-side multi-hop versus equal-budget in-context chain-of-thought.

The disk arm resolves hops with durable search and sends only the resolved
answer plus citations. The in-context arm receives retrieved chain evidence and
is asked to reason over it. Both arms are trimmed to the same prompt-token
budget.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import (bonsai_bench, c1, config, long_context, mind_store,
                    mind_search, tokens)  # noqa: E402

DEFAULT_SEED = 20270113
TASKS = ("N2", "N9")
ARMS = ("disk_resolved", "in_context_cot")
BUDGET = 1024


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _post_chat(engine_url: str, messages: list[dict], *, max_tokens: int = 220) -> dict:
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


def _case(task: str, seed: int) -> dict:
    if task == "N2":
        return bonsai_bench.n2_multihop(seed, index=0, hops=4)
    return bonsai_bench.n9_long_multihop(seed, index=0, hops=8,
                                         filler_turns=180, scale_hint=12)


def _fit_messages(system: str, user: str, budget: int) -> tuple[list[dict], int]:
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    while tokens.estimate_messages_tokens(messages) > budget:
        if len(messages[-1]["content"]) > 800:
            messages[-1]["content"] = messages[-1]["content"][:-400]
        elif len(messages) > 1:
            messages.pop()
        else:
            break
    return messages, tokens.estimate_messages_tokens(messages)


def _disk_messages(mind: str, case: dict, budget: int) -> tuple[list[dict], int, dict]:
    question = case["question"]
    search = long_context.search_answer(mind, question, beam=8, max_steps=12)
    system = ("Answer from the disk-resolved evidence only. Give the exact "
              "terminal code and cite every EP marker supplied.")
    user = (f"Question: {question}\n\nDisk answer:\n{search['answer']}\n\n"
            "Citations:\n" + ", ".join(search["citations"][:12]))
    messages, estimate = _fit_messages(system, user, budget)
    return messages, estimate, search


def _cot_messages(mind: str, case: dict, budget: int) -> tuple[list[dict], int]:
    question = case["question"]
    retrieved = long_context.multi_query_retrieve(mind, question, limit=64)
    lines = []
    for hit in retrieved:
        marker = hit.get("src") or hit.get("ref") or ""
        text = " ".join((hit.get("text") or "").split())
        lines.append(f"- {marker}: {text}")
    system = ("Reason over the retrieved evidence step by step. Give the exact "
              "terminal code and cite every used EP marker.")
    user = f"Question: {question}\n\nEvidence:\n" + "\n".join(lines)
    return _fit_messages(system, user, budget)


def run_arm(task: str, arm: str, seed: int, *, engine_url: str, home: str,
            run_id: str, fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    case = _case(task, seed)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
    mind = mind_store.create(f"e1-{seed}-{run_id}-{task}-{arm}-{safe}")["mind_id"]
    ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
    search_meta = {}
    try:
        if arm == "disk_resolved":
            messages, estimate, search_meta = _disk_messages(mind, case, BUDGET)
        else:
            messages, estimate = _cot_messages(mind, case, BUDGET)
        out = _post_chat(engine_url, messages)
        status = "ok"
        error = None
        reply = out["reply"]
        usage = out["usage"]
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        messages, estimate, reply, usage = [], 0, "", {}
    scored = bonsai_bench.evaluate(mind, case, reply)
    return {
        "task": task,
        "arm": arm,
        "seed": seed,
        "budget": BUDGET,
        "status": status,
        "error": error,
        "ingest": ingest["mode"],
        "prompt_tokens_estimate": estimate,
        "prompt_tokens_actual": usage.get("prompt_tokens"),
        "completion_tokens_actual": usage.get("completion_tokens"),
        "passed": bool(scored.get("passed")),
        "metrics": scored.get("metrics", {}),
        "reply": reply,
        "request_messages": messages,
        "search": search_meta.get("search") if isinstance(search_meta, dict) else {},
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "e1_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "disk_side_multihop.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = []
    for task in TASKS:
        for arm in ARMS:
            row = run_arm(task, arm, a.seed, engine_url=a.engine_url,
                          home=a.home, run_id=run_id, fingerprint=fingerprint)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in (
                "task", "arm", "status", "prompt_tokens_actual", "passed",
                "wall_s")}, sort_keys=True), flush=True)
    disk = [r for r in rows if r["arm"] == "disk_resolved"]
    cot = [r for r in rows if r["arm"] == "in_context_cot"]
    disk_success = sum(1 for r in disk if r.get("passed"))
    cot_success = sum(1 for r in cot if r.get("passed"))
    verdict = "kept" if disk_success >= cot_success else "killed"
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "budget": BUDGET,
        "model_fingerprint": fingerprint,
        "rows": rows,
        "summary": {
            "disk_resolved_success": f"{disk_success}/{len(disk)}",
            "in_context_cot_success": f"{cot_success}/{len(cot)}",
            "verdict": verdict,
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"out": str(a.out), "summary": payload["summary"]},
                     indent=2, sort_keys=True))
    return 0 if verdict == "kept" else 1


if __name__ == "__main__":
    raise SystemExit(main())
