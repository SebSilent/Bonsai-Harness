#!/usr/bin/env python3
"""True ~500k-token first-class long-context stress.

This experiment concatenates real repository docs/code into a large corpus and
runs the first-class oversized-query path:
`should_use_long_context -> ingest/chunk -> retrieve -> bounded request`.

It measures retrieval hit rate, citation recall, prompt tokens, latency, and
answer correctness for both the deterministic oracle and the live model. The
baseline is naive truncation of the raw transcript to the 16k budget.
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
from scripts.long_corpus_real_docs import build_real_doc_cases  # noqa: E402


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _sub_mind(base: str, case_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case_id)
    return mind_store.create(f"{base}.fc.{safe}")["mind_id"]


def _post_chat(port: int, messages: list[dict], *, max_tokens: int = 320) -> dict:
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


def run_first_class(cases: list[dict], *, port: int | None, base_mind: str,
                    budget_tokens: int = 16384, lane: str = "c1",
                    engine_url: str = "") -> dict:
    lane_fp = c1.served_fingerprint(
        engine_url or (f"http://127.0.0.1:{port}/v1" if port else ""),
        expect_adapter=(lane == "c1"), grammar_mode="plain", lane=lane)
    rows = []
    for case in cases:
        started = time.time()
        live_mind = _sub_mind(base_mind + ".raw", case["id"])
        oracle_mind = _sub_mind(base_mind + ".pre", case["id"])
        live_ingest = bonsai_bench.ingest_case(live_mind, case, mode="raw")
        oracle_ingest = bonsai_bench.ingest_case(oracle_mind, case,
                                                 mode="pre-distilled")

        # First-class oversized-query request. The "percept" is the full corpus
        # plus the question, exactly as an ordinary harness turn would receive it.
        oversized_text = "\n".join(
            f"[{t.get('marker')}] {t.get('text')}" for t in case["turns"]
        ) + "\n\n" + case["question"]
        is_oversized = long_context.should_use_long_context(
            oversized_text, budget_tokens, mind_id=live_mind)
        req = long_context.long_context_request(
            live_mind, case["id"], oversized_text, window=budget_tokens,
            question=case["question"], limit=12)
        prompt_estimate = tokens.estimate_messages_tokens(req["messages"])

        retrieved = long_context.multi_query_retrieve(
            live_mind, case["question"], limit=12)
        retrieval = long_context.evaluate_retrieval(case, retrieved)
        oracle = long_context.answer_for_case(oracle_mind, case)
        oracle_score = bonsai_bench.evaluate(oracle_mind, case, oracle["answer"])

        naive = long_context.naive_truncation_answer(case, budget_tokens=budget_tokens)
        naive_score = bonsai_bench.evaluate(mind_store.create()["mind_id"], case,
                                            naive["answer"])

        live = None
        live_scores = {"model_only": {"passed": False, "metrics": {}},
                       "augmented": {"passed": False, "metrics": {}}}
        if port is not None:
            try:
                out = _post_chat(port, req["messages"])
                raw_reply = out["reply"]
                reply = long_context.augment_citations(case, raw_reply, retrieved)
                live = {"raw_reply_len": len(raw_reply), "reply_len": len(reply),
                        "usage": out["usage"], "model": out.get("model")}
                live_scores = bonsai_bench.score_live_reply(
                    live_mind, case, raw_reply, reply)
            except Exception as exc:  # noqa: BLE001
                live = {"error": f"{type(exc).__name__}: {exc}"}
                live_scores = {
                    "model_only": {"passed": False,
                                   "metrics": {"error": str(exc)}},
                    "augmented": {"passed": False,
                                  "metrics": {"error": str(exc)}},
                }

        rows.append({
            "case": case["id"],
            "family": case["family"],
            "first_class_triggered": bool(is_oversized),
            "ingest": {"live": live_ingest["mode"],
                       "oracle": oracle_ingest["mode"]},
            "model_fingerprint": lane_fp,
            "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
            "prompt_tokens_estimate": prompt_estimate,
            "retrieval": retrieval,
            "oracle_passed": bool(oracle_score.get("passed")),
            "oracle_metrics": oracle_score.get("metrics", {}),
            "naive_passed": bool(naive_score.get("passed")),
            "naive_truncated": naive["truncated"],
            "live_passed": bool(live_scores["model_only"].get("passed")) if port else None,
            "request_messages": req["messages"],
            "retrieved": retrieved,
            "live_model_only": live_scores["model_only"],
            "live_augmented": live_scores["augmented"],
            "live_metrics": live_scores["model_only"].get("metrics", {}) if port else {},
            "live": live,
            "wall_s": round(time.time() - started, 2),
        })

    def rate(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return sum(1 for v in vals if v) / max(1, len(vals)) if vals else None

    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "lane": f"first_class_long_context_{lane}",
        "model_fingerprint": lane_fp,
        "total": len(rows),
        "first_class_triggered": sum(1 for r in rows if r["first_class_triggered"]),
        "oracle_passed": sum(1 for r in rows if r["oracle_passed"]),
        "oracle_rate": rate("oracle_passed"),
        "naive_passed": sum(1 for r in rows if r["naive_passed"]),
        "naive_rate": rate("naive_passed"),
        "live_passed": sum(1 for r in rows if r.get("live_passed")),
        "live_rate": rate("live_passed"),
        "avg_prompt_tokens_estimate": avg("prompt_tokens_estimate"),
        "avg_corpus_tokens_estimate": avg("corpus_tokens_estimate"),
        "avg_wall_s": avg("wall_s"),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=707)
    ap.add_argument("--target-tokens", type=int, default=500_000)
    ap.add_argument("--budget-tokens", type=int, default=16384)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "long_corpus_first_class_500k.json")
    a = ap.parse_args()

    cases = build_real_doc_cases(a.seed, target_tokens=a.target_tokens)
    result = run_first_class(cases, port=a.port,
                             base_mind=f"first-class-500k-{a.seed}-{int(time.time())}",
                             budget_tokens=a.budget_tokens, lane=a.lane,
                             engine_url=a.engine_url)
    manifest = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": result["model_fingerprint"],
        "target_tokens": a.target_tokens,
        "budget_tokens": a.budget_tokens,
        "bench_manifest": bonsai_bench.manifest(cases),
        "result": result,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "total": result["total"],
        "oracle_passed": result["oracle_passed"],
        "naive_passed": result["naive_passed"],
        "live_passed": result["live_passed"],
        "avg_prompt_tokens_estimate": result["avg_prompt_tokens_estimate"],
        "avg_corpus_tokens_estimate": result["avg_corpus_tokens_estimate"],
        "avg_wall_s": result["avg_wall_s"],
        "rows": [
            {"case": r["case"], "oracle": r["oracle_passed"],
             "naive": r["naive_passed"], "live": r.get("live_passed"),
             "citation_recall": r["retrieval"]["citation_recall"],
             "value_in_retrieval": r["retrieval"]["value_in_retrieval"],
             "prompt_tokens": r["prompt_tokens_estimate"],
             "corpus_tokens": r["corpus_tokens_estimate"],
             "wall_s": r["wall_s"]}
            for r in result["rows"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
