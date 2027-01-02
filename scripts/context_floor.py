#!/usr/bin/env python3
"""Context floor search.

Sends N1/N2 tasks through an artificial-context prompt trimmed to fixed token
budgets. The floor is the smallest budget where both task families pass.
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

DEFAULT_SEED = 20270107
BUDGETS = (512, 256, 128, 64)
TASKS = ("N1", "N2")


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


def _case(task: str, seed: int) -> dict:
    if task == "N1":
        return bonsai_bench.n1_needle(seed, facts=5, filler_turns=80,
                                      index=0, scale_hint=16)
    return bonsai_bench.n2_multihop(seed, index=0, hops=4)


def _messages_for_budget(mind: str, case: dict, budget: int) -> tuple[list[dict], int]:
    question = case["question"]
    retrieved = long_context.multi_query_retrieve(mind, question, limit=64)
    lines = []
    used = 0
    for hit in retrieved:
        marker = hit.get("src") or hit.get("ref") or ""
        text = " ".join((hit.get("text") or "").split())
        line = f"- {marker}: {text}"
        cost = tokens.estimate_tokens(line)
        if used + cost > budget:
            continue
        lines.append(line)
        used += cost
    system = ("Answer from the supplied evidence only. Give the exact value and "
              "cite every required EP marker. If absent, answer: not stated.")
    user = f"Question: {question}\n\nEvidence:\n" + "\n".join(lines)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    return messages, tokens.estimate_messages_tokens(messages)


def run_cell(task: str, seed: int, budget: int, *, engine_url: str,
             home: str, run_id: str, fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    case = _case(task, seed)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
    mind = mind_store.create(f"context-floor-{seed}-{run_id}-{task}-{budget}-{safe}")["mind_id"]
    ingest = bonsai_bench.ingest_case(mind, case, mode="raw")
    try:
        messages, prompt_estimate = _messages_for_budget(mind, case, budget)
        out = _post_chat(engine_url, messages)
        status = "ok"
        error = None
        reply = out["reply"]
        usage = out["usage"]
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        messages, prompt_estimate, reply, usage = [], 0, "", {}
    scored = bonsai_bench.evaluate(mind, case, reply)
    return {
        "task": task,
        "seed": seed,
        "budget": budget,
        "status": status,
        "error": error,
        "ingest": ingest["mode"],
        "prompt_tokens_estimate": prompt_estimate,
        "prompt_tokens_actual": usage.get("prompt_tokens"),
        "completion_tokens_actual": usage.get("completion_tokens"),
        "passed": bool(scored.get("passed")),
        "metrics": scored.get("metrics", {}),
        "reply": reply,
        "request_messages": messages,
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def summarize(rows: list[dict]) -> dict:
    out = {}
    for budget in BUDGETS:
        b_rows = [r for r in rows if r["budget"] == budget]
        out[str(budget)] = {
            "passed": sum(1 for r in b_rows if r.get("passed")),
            "total": len(b_rows),
            "tasks": {r["task"]: bool(r.get("passed")) for r in b_rows},
            "prompt_tokens_actual": {r["task"]: r.get("prompt_tokens_actual")
                                     for r in b_rows},
        }
    passing = [b for b in BUDGETS
               if all(r.get("passed") for r in rows
                      if r["budget"] == b and r["status"] == "ok")
               and len([r for r in rows if r["budget"] == b]) == len(TASKS)]
    return {
        "by_budget": out,
        "floor": min(passing) if passing else None,
        "verdict": "kept" if passing else "killed",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "context_floor_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "context_floor.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = []
    for budget in BUDGETS:
        for task in TASKS:
            row = run_cell(task, a.seed, budget, engine_url=a.engine_url,
                           home=a.home, run_id=run_id, fingerprint=fingerprint)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in (
                "task", "budget", "status", "prompt_tokens_actual",
                "passed", "wall_s")}, sort_keys=True), flush=True)
    summary = summarize(rows)
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "budgets": list(BUDGETS),
        "tasks": list(TASKS),
        "summary": summary,
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"out": str(a.out), "summary": summary}, indent=2, sort_keys=True))
    return 0 if summary["floor"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
