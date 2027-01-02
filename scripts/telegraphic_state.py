#!/usr/bin/env python3
"""E4 telegraphic state compression.

Compares full evidence lines against key/value telegraphy at the same prompt
budget. Metrics are actual prompt tokens, task success/recall, and savings.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import (bonsai_bench, c1, config, long_context, mind_store,
                    tokens)  # noqa: E402

DEFAULT_SEED = 20270115
TASKS = ("N1", "N9")
BUDGET = 1024
_ENTITY = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*\b")
_VALUE = re.compile(r"\b[0-9]{2,}\b")
_CODE_VALUE = re.compile(r"\b(?:is|are|code|holds|routes to)\s+([a-z]{4,})\b", re.I)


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
    if task == "N1":
        return bonsai_bench.n1_needle(seed, facts=6, filler_turns=220,
                                      index=0, scale_hint=24)
    return bonsai_bench.n9_long_multihop(seed, index=0, hops=8,
                                         filler_turns=220, scale_hint=24)


def _telegraph(line: str) -> str:
    marker = re.search(r"(EP:[0-9]+)", line)
    ents = [e for e in _ENTITY.findall(line) if not e.startswith("EP")]
    vals = _VALUE.findall(line) + _CODE_VALUE.findall(line)
    parts = []
    if ents:
        parts.append("keys=" + ",".join(dict.fromkeys(ents[:4])))
    if vals:
        parts.append("vals=" + ",".join(dict.fromkeys(vals[:4])))
    if marker:
        parts.append("cite=" + marker.group(1))
    if not parts:
        parts.append("text=" + " ".join(line.split())[:80])
    return " ".join(parts)


def _fit_messages(system: str, user: str, budget: int) -> tuple[list[dict], int]:
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    while tokens.estimate_messages_tokens(messages) > budget:
        if len(messages[-1]["content"]) > 800:
            messages[-1]["content"] = messages[-1]["content"][:-350]
        elif len(messages) > 1:
            messages.pop()
        else:
            break
    return messages, tokens.estimate_messages_tokens(messages)


def run_arm(task: str, arm: str, seed: int, *, engine_url: str, home: str,
            run_id: str, fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    case = _case(task, seed)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
    mind = mind_store.create(f"e4-{seed}-{run_id}-{task}-{arm}-{safe}")["mind_id"]
    ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
    question = case["question"]
    retrieved = long_context.multi_query_retrieve(mind, question, limit=64)
    lines = []
    for hit in retrieved:
        marker = hit.get("src") or hit.get("ref") or ""
        text = " ".join((hit.get("text") or "").split())
        if arm == "telegraphic":
            line = f"{marker} {_telegraph(text)}"
        else:
            line = f"{marker}: {text}"
        lines.append(line)
    system = ("Answer from the supplied evidence only. Give the exact value and "
              "cite every required EP marker. If absent, answer: not stated.")
    user = f"Question: {question}\n\nEvidence:\n" + "\n".join(lines)
    messages, estimate = _fit_messages(system, user, BUDGET)
    try:
        out = _post_chat(engine_url, messages)
        reply = out["reply"]
        usage = out["usage"]
        status = "ok"
        error = None
    except Exception as exc:  # noqa: BLE001
        reply = ""
        usage = {}
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
    scored = bonsai_bench.evaluate(mind, case, reply)
    retrieval = long_context.evaluate_retrieval(case, retrieved)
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
        "retrieval": retrieval,
        "reply": reply,
        "request_messages": messages,
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "e4_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "telegraphic_state.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = []
    for task in TASKS:
        for arm in ("static", "telegraphic"):
            row = run_arm(task, arm, a.seed, engine_url=a.engine_url,
                          home=a.home, run_id=run_id, fingerprint=fingerprint)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in (
                "task", "arm", "status", "prompt_tokens_actual", "passed",
                "wall_s")}, sort_keys=True), flush=True)
    static = [r for r in rows if r["arm"] == "static"]
    tele = [r for r in rows if r["arm"] == "telegraphic"]
    static_pass = sum(1 for r in static if r.get("passed"))
    tele_pass = sum(1 for r in tele if r.get("passed"))
    static_tokens = sum(r.get("prompt_tokens_actual") or 0 for r in static)
    tele_tokens = sum(r.get("prompt_tokens_actual") or 0 for r in tele)
    savings = (static_tokens - tele_tokens) / static_tokens if static_tokens else 0.0
    recall_drop = (static_pass - tele_pass) / max(1, len(static))
    kept = recall_drop <= 0.05 and savings >= 0.50
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "budget": BUDGET,
        "model_fingerprint": fingerprint,
        "rows": rows,
        "summary": {
            "static_success": f"{static_pass}/{len(static)}",
            "telegraphic_success": f"{tele_pass}/{len(tele)}",
            "static_prompt_tokens": static_tokens,
            "telegraphic_prompt_tokens": tele_tokens,
            "token_savings": round(savings, 4),
            "success_drop": round(recall_drop, 4),
            "verdict": "kept" if kept else "killed",
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"out": str(a.out), "summary": payload["summary"]},
                     indent=2, sort_keys=True))
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
