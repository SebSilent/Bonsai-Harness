#!/usr/bin/env python3
"""Context-curve sweep: desk versus transcript, digest, and lexical RAG.

The curve measures whether compiled artificial context keeps prompt cost flat
as episode length grows while raw replay, compact digests, and lexical retrieval
grow or collapse under shrinking model windows.

Outputs:
  - eval-artifacts/context_curve.json (full raw rows)
  - docs/artifacts/curve-data.json (committed curve summary)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import (bonsai_bench, c1, config, desk_runtime, long_context,
                    mind_store, tokens)  # noqa: E402

WINDOWS = (16384, 8192, 4096, 2048, 1024, 512)
EPISODES = (10, 100, 1000)
ARMS = ("desk", "transcript", "digest", "rag")
DEFAULT_SEED = 20270103


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _turns_text(case: dict) -> str:
    return "\n".join(f"[{t.get('marker')}] {t.get('text')}" for t in case["turns"])


def _truncate_to_budget(text: str, budget_tokens: int) -> tuple[str, int, bool]:
    parts = []
    used = 0
    truncated = False
    for line in text.splitlines():
        cost = tokens.estimate_tokens(line + "\n")
        if used + cost > budget_tokens:
            truncated = True
            break
        parts.append(line)
        used += cost
    return "\n".join(parts), used, truncated


def _digest_context(case: dict, budget_tokens: int) -> tuple[str, int, bool]:
    rows = [{"text": t.get("text", ""), "marker": t.get("marker", ""),
             "ext_id": t.get("marker", "")} for t in case["turns"]]
    digest = long_context._digest(rows)
    clipped, cost, truncated = _truncate_to_budget(digest, budget_tokens)
    return clipped, cost, truncated


def _rag_context(case: dict, question: str, budget_tokens: int) -> tuple[str, int, bool]:
    q_terms = long_context._terms(question)
    scored = []
    for i, turn in enumerate(case["turns"]):
        text = turn.get("text", "")
        terms = long_context._terms(text)
        score = len(q_terms & terms)
        if score or any(term in text for term in q_terms):
            scored.append((score, i, turn))
    scored.sort(key=lambda x: (-x[0], x[1]))
    parts = []
    used = 0
    truncated = False
    for _score, _i, turn in scored:
        line = f"[{turn.get('marker')}] {turn.get('text')}"
        cost = tokens.estimate_tokens(line)
        if used + cost > budget_tokens:
            truncated = True
            continue
        parts.append(line)
        used += cost
    return "\n".join(parts), used, truncated


def _messages_for_arm(arm: str, case: dict, mind: str, *, window: int,
                      tools=None) -> tuple[list[dict], int, bool]:
    question = case["question"]
    if arm == "desk":
        built = desk_runtime.build_request(
            mind, case["id"], question, window=window, tools=tools or [],
            variant="B")
        estimate = tokens.estimate_messages_tokens(built["messages"])
        return built["messages"], estimate, False
    reserve = 1024
    budget = max(128, window - reserve)
    if arm == "transcript":
        context, estimate, truncated = _truncate_to_budget(_turns_text(case), budget)
    elif arm == "digest":
        context, estimate, truncated = _digest_context(case, budget)
    elif arm == "rag":
        context, estimate, truncated = _rag_context(case, question, budget)
    else:
        raise ValueError(f"unknown arm {arm}")
    system = ("Answer from the supplied context only. Give the exact value and "
              "cite the EP marker. If the context does not state it, answer: "
              "not stated.")
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}], estimate, truncated


def _engine_root(engine_url: str) -> str:
    url = str(engine_url or "").rstrip("/")
    for suffix in ("/chat/completions", "/v1", "/"):
        if url.endswith(suffix):
            url = url[:-len(suffix)]
    return url


def _metrics_snapshot(engine_url: str) -> dict:
    import httpx
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(_engine_root(engine_url) + "/metrics")
            r.raise_for_status()
            text = r.text
    except Exception:  # noqa: BLE001 - metrics are optional
        return {}
    wanted = {
        "prompt_tokens_total": "llamacpp:prompt_tokens_total",
        "prompt_tokens_cached_total": "llamacpp:prompt_tokens_cached_total",
        "prompt_seconds_total": "llamacpp:prompt_seconds_total",
        "tokens_predicted_total": "llamacpp:tokens_predicted_total",
        "tokens_predicted_seconds_total": "llamacpp:tokens_predicted_seconds_total",
    }
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        key = line.split(" ", 1)[0]
        for name, metric in wanted.items():
            if key == metric:
                try:
                    out[name] = float(line.split(" ", 1)[1])
                except (IndexError, ValueError):
                    pass
    return out


def _stream_first_token(engine_url: str, messages: list[dict], *,
                        max_tokens: int = 180) -> dict:
    import httpx
    started = time.time()
    ttft = None
    reply = []
    usage = {}
    body = {
        "messages": messages,
        "model": config.ENGINE_NAME or "bonsai",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with httpx.Client(timeout=600.0) as client:
        with client.stream("POST", engine_url.rstrip("/") + "/chat/completions",
                           headers={"Content-Type": "application/json"},
                           json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if data.get("usage"):
                    usage = data.get("usage") or {}
                for choice in data.get("choices") or []:
                    delta = (choice.get("delta") or {}).get("content") or ""
                    if delta:
                        if ttft is None:
                            ttft = time.time() - started
                        reply.append(delta)
    return {"reply": "".join(reply), "usage": usage,
            "ttft_s": round(ttft, 4) if ttft is not None else None,
            "wall_s": round(time.time() - started, 4)}


def _prefix_cache_probe(engine_url: str, case: dict, mind: str, *,
                        window: int, steps: int, fingerprint: dict) -> dict:
    rows = []
    for step in range(steps):
        before = _metrics_snapshot(engine_url)
        try:
            messages, prompt_estimate, truncated = _messages_for_arm(
                "desk", case, mind, window=window, tools=[])
            out = _stream_first_token(engine_url, messages)
            after = _metrics_snapshot(engine_url)
            processed = max(0.0, after.get("prompt_tokens_total", 0) -
                            before.get("prompt_tokens_total", 0))
            cached = max(0.0, after.get("prompt_tokens_cached_total", 0) -
                         before.get("prompt_tokens_cached_total", 0))
            denom = processed + cached
            rows.append({
                "step": step,
                "status": "ok",
                "prompt_tokens_estimate": prompt_estimate,
                "prompt_tokens_actual": out.get("usage", {}).get("prompt_tokens"),
                "cached_tokens": out.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens"),
                "metrics_processed_delta": processed,
                "metrics_cached_delta": cached,
                "cache_hit_rate": round(cached / denom, 4) if denom else None,
                "ttft_s": out.get("ttft_s"),
                "wall_s": out.get("wall_s"),
                "truncated": truncated,
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "step": step, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
    ok = [r for r in rows if r.get("status") == "ok"]
    ttfts = [r.get("ttft_s") for r in ok if isinstance(r.get("ttft_s"), (int, float))]
    walls = [r.get("wall_s") for r in ok if isinstance(r.get("wall_s"), (int, float))]
    hits = [r.get("cache_hit_rate") for r in ok if isinstance(r.get("cache_hit_rate"), (int, float))]
    return {
        "window": window,
        "steps": steps,
        "model_fingerprint": fingerprint,
        "rows": rows,
        "ttft_first": ttfts[0] if ttfts else None,
        "ttft_last": ttfts[-1] if ttfts else None,
        "ttft_delta": round(ttfts[-1] - ttfts[0], 4) if len(ttfts) >= 2 else None,
        "wall_first": walls[0] if walls else None,
        "wall_last": walls[-1] if walls else None,
        "wall_delta": round(walls[-1] - walls[0], 4) if len(walls) >= 2 else None,
        "cache_hit_rate_avg": round(sum(hits) / len(hits), 4) if hits else None,
    }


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
        "status": "ok",
    }


def build_case(seed: int, episode_length: int) -> dict:
    facts = 4
    # Keep total turns near the requested episode length. N1 inserts fact turns
    # between filler turns, so use filler_turns close to episode_length.
    case = bonsai_bench.n1_needle(seed, facts=facts,
                                  filler_turns=max(1, episode_length - facts),
                                  index=0, scale_hint=24)
    case["corpus_tokens_estimate"] = tokens.estimate_tokens(_turns_text(case))
    return case


def run_cell(arm: str, seed: int, episode_length: int, window: int, *,
             engine_url: str, base_mind: str, fingerprint: dict) -> dict:
    started = time.time()
    case = build_case(seed, episode_length)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
    mind = mind_store.create(f"{base_mind}.{arm}.{window}.{safe}")["mind_id"]
    ingest = bonsai_bench.ingest_case(mind, case, mode="raw")
    tools = []
    try:
        messages, prompt_estimate, truncated = _messages_for_arm(
            arm, case, mind, window=window, tools=tools)
    except Exception as exc:  # noqa: BLE001
        return {
            "arm": arm, "seed": seed, "episode_length": episode_length,
            "window": window, "status": "build_failed",
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(time.time() - started, 2),
            "ingest": ingest["mode"],
            "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
            "model_fingerprint": fingerprint,
        }
    try:
        out = _post_chat(engine_url, messages)
        reply = out["reply"]
        usage = out["usage"]
        status = "ok"
        error = None
    except Exception as exc:  # noqa: BLE001
        reply = ""
        usage = {}
        status = "engine_failed"
        error = f"{type(exc).__name__}: {exc}"
    scored = bonsai_bench.evaluate(mind, case, reply)
    return {
        "arm": arm,
        "seed": seed,
        "episode_length": episode_length,
        "window": window,
        "task": case["id"],
        "family": case["family"],
        "status": status,
        "error": error,
        "ingest": ingest["mode"],
        "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
        "prompt_tokens_estimate": prompt_estimate,
        "prompt_tokens_actual": usage.get("prompt_tokens"),
        "completion_tokens_actual": usage.get("completion_tokens"),
        "truncated": truncated,
        "passed": bool(scored.get("passed")),
        "metrics": scored.get("metrics", {}),
        "reply": reply,
        "request_messages": messages,
        "usage": usage,
        "model": out.get("model") if status == "ok" else None,
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def summarize(rows: list[dict]) -> dict:
    out = {"arms": {}, "cells": []}
    for arm in ARMS:
        by_window = {}
        for window in WINDOWS:
            arm_rows = [r for r in rows if r["arm"] == arm and r["window"] == window]
            by_window[str(window)] = {
                "episodes": {},
                "success": sum(1 for r in arm_rows if r.get("passed")),
                "total": len(arm_rows),
            }
            for ep in EPISODES:
                ep_rows = [r for r in arm_rows if r.get("episode_length") == ep]
                actual = [r.get("prompt_tokens_actual") for r in ep_rows
                          if isinstance(r.get("prompt_tokens_actual"), int)]
                wall = [r.get("wall_s") for r in ep_rows
                        if isinstance(r.get("wall_s"), (int, float))]
                by_window[str(window)]["episodes"][str(ep)] = {
                    "passed": sum(1 for r in ep_rows if r.get("passed")),
                    "total": len(ep_rows),
                    "success_rate": round(sum(1 for r in ep_rows if r.get("passed")) / len(ep_rows), 4) if ep_rows else None,
                    "prompt_tokens_actual_avg": round(sum(actual) / len(actual), 2) if actual else None,
                    "prompt_tokens_actual_max": max(actual) if actual else None,
                    "wall_s_avg": round(sum(wall) / len(wall), 2) if wall else None,
                    "statuses": sorted({r.get("status") for r in ep_rows}),
                }
        out["arms"][arm] = by_window
    out["cells"] = rows
    return out


def kill_criterion(summary: dict) -> dict:
    """Return a verdict for desk prompt-cost flatness."""
    desk = summary["arms"].get("desk", {})
    verdicts = []
    for window, data in desk.items():
        eps = data.get("episodes", {})
        base = eps.get("10", {}).get("prompt_tokens_actual_avg")
        for ep in ("100", "1000"):
            val = eps.get(ep, {}).get("prompt_tokens_actual_avg")
            if base and val:
                growth = (val - base) / base
                verdicts.append({
                    "window": int(window),
                    "episode_length": int(ep),
                    "base_prompt_tokens": base,
                    "prompt_tokens": val,
                    "growth": round(growth, 4),
                    "wounded": growth > 0.25,
                })
    wounded = [v for v in verdicts if v["wounded"]]
    return {
        "flat_cost_claim": "wounded" if wounded else "kept",
        "threshold": 0.25,
        "wounded_cells": wounded,
        "all_cells": verdicts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--lane", choices=["c1", "base"], default="base")
    ap.add_argument("--windows", nargs="*", type=int, default=list(WINDOWS))
    ap.add_argument("--episode-lengths", nargs="*", type=int, default=list(EPISODES))
    ap.add_argument("--arms", nargs="*", choices=ARMS, default=list(ARMS))
    ap.add_argument("--prefix-cache-steps", type=int, default=3)
    ap.add_argument("--prefix-cache-windows", nargs="*", type=int,
                    default=[16384, 8192, 4096])
    ap.add_argument("--prefix-cache-episode", type=int, default=100)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "context_curve.json")
    ap.add_argument("--data-out", type=Path,
                    default=ROOT / "docs" / "artifacts" / "curve-data.json")
    a = ap.parse_args()
    engine_url = a.engine_url or f"http://127.0.0.1:{a.port}/v1"
    fingerprint = c1.served_fingerprint(
        engine_url, expect_adapter=(a.lane == "c1"),
        grammar_mode="plain", lane=a.lane)
    rows = []
    for episode_length in a.episode_lengths:
        for window in a.windows:
            for arm in a.arms:
                row = run_cell(arm, a.seed, episode_length, window,
                               engine_url=engine_url,
                               base_mind=f"context-curve-{a.seed}-{int(time.time())}",
                               fingerprint=fingerprint)
                rows.append(row)
                print(json.dumps({k: row.get(k) for k in (
                    "arm", "episode_length", "window", "status",
                    "prompt_tokens_actual", "passed", "wall_s")},
                    sort_keys=True), flush=True)
    summary = summarize(rows)
    summary["kill_criterion"] = kill_criterion(summary)

    prefix_cache = []
    if a.prefix_cache_steps > 0 and a.prefix_cache_windows:
        case = build_case(a.seed, a.prefix_cache_episode)
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
        for window in a.prefix_cache_windows:
            mind = mind_store.create(f"context-curve-cache-{a.seed}-{int(time.time())}.{window}.{safe}")["mind_id"]
            bonsai_bench.ingest_case(mind, case, mode="raw")
            prefix_cache.append(_prefix_cache_probe(
                engine_url, case, mind, window=window,
                steps=a.prefix_cache_steps, fingerprint=fingerprint))
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "engine_url": engine_url,
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "windows": a.windows,
        "episode_lengths": a.episode_lengths,
        "arms": a.arms,
        "summary": summary,
        "prefix_cache": prefix_cache,
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    a.data_out.parent.mkdir(parents=True, exist_ok=True)
    a.data_out.write_text(json.dumps({
        "generated": payload["generated"],
        "seed": payload["seed"],
        "git_commit": payload["git_commit"],
        "engine_url": payload["engine_url"],
        "lane": payload["lane"],
        "model_fingerprint": payload["model_fingerprint"],
        "windows": payload["windows"],
        "episode_lengths": payload["episode_lengths"],
        "arms": payload["arms"],
        "summary": payload["summary"],
        "kill_criterion": payload["summary"]["kill_criterion"],
        "prefix_cache": payload["prefix_cache"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "data_out": str(a.data_out),
        "kill_criterion": payload["summary"]["kill_criterion"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
