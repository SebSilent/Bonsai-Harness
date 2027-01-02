#!/usr/bin/env python3
"""Synthetic long-corpus experiment for the 16k -> 500k emulation goal.

This script compares two deterministic lanes:

* evidence-first long-context: chunking + retrieval + durable pins;
* naive truncation: raw transcript prefix cut to the prompt budget.

It can also run the live C1/base evidence-first lanes through a served engine.
Outputs are written under `eval-artifacts/`.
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
from scripts.long_context_model_experiment import run_model_lane  # noqa: E402


def _case_token_estimate(case: dict) -> int:
    return tokens.estimate_tokens(" ".join(t.get("text", "") for t in case.get("turns") or []))


def build_corpus_cases(seed: int = 101, *, target_tokens: int = 500_000) -> list[dict]:
    """Build a deterministic synthetic long corpus with five task shapes.

    `target_tokens` is a harness estimate, not provider-exact. The cases are:
    needle, multi-hop, superseded fact, distractor/near-duplicate, abstention.
    """
    # The harness estimates 4 chars/token and filler words average ~6 chars,
    # so one `scale_hint=60` filler turn is roughly 90 estimated tokens.
    scale_hint = 60
    filler_turns = max(800, int(target_tokens / 90))
    n1 = bonsai_bench.n1_needle(seed, facts=12, filler_turns=filler_turns,
                                index=0, scale_hint=scale_hint)
    n9 = bonsai_bench.n9_long_multihop(seed, index=0, hops=8,
                                       filler_turns=filler_turns,
                                       scale_hint=scale_hint)
    n12 = bonsai_bench.n12_long_superseded(seed, index=0, updates=16,
                                           filler_turns=filler_turns,
                                           scale_hint=scale_hint)
    n13 = bonsai_bench.n13_long_near_duplicate(seed, index=0, entities=50,
                                               filler_turns=filler_turns,
                                               scale_hint=scale_hint)
    n10 = bonsai_bench.n10_long_adversarial(seed, index=0, distractors=32,
                                            filler_turns=filler_turns,
                                            scale_hint=scale_hint)
    cases = [n1, n9, n12, n13, n10]
    for case in cases:
        case["corpus_tokens_estimate"] = _case_token_estimate(case)
    return cases


def _sub_mind(base: str, case_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case_id)
    return mind_store.create(f"{base}.corpus.{safe}")["mind_id"]


def run_evidence_first_oracle(cases: list[dict], *, base_mind: str,
                              engine_url: str = "",
                              lane: str = "deterministic") -> dict:
    lane_fp = c1.served_fingerprint(
        engine_url, expect_adapter=(lane == "c1"),
        grammar_mode="plain", lane=lane)
    rows = []
    for case in cases:
        started = time.time()
        mind = _sub_mind(base_mind, case["id"])
        ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
        out = long_context.answer_for_case(mind, case)
        scored = bonsai_bench.evaluate(mind, case, out["answer"])
        retrieval = long_context.evaluate_retrieval(case, out["retrieved"])
        req = long_context.final_answer_request(mind, case)
        prompt_estimate = tokens.estimate_tokens(
            "\n".join(m.get("content", "") for m in req["messages"]))
        rows.append({
            "case": case["id"],
            "family": case["family"],
            "ingest": ingest["mode"],
            "model_fingerprint": lane_fp,
            "passed": bool(scored.get("passed")),
            "metrics": scored.get("metrics", {}),
            "retrieval": retrieval,
            "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
            "prompt_tokens_estimate": prompt_estimate,
            "wall_s": round(time.time() - started, 2),
            "answer": out["answer"][:300],
        })
    passed = sum(1 for r in rows if r["passed"])
    return {"lane": f"evidence_first_oracle_{lane}",
            "model_fingerprint": lane_fp,
            "total": len(rows), "passed": passed,
            "rate": round(passed / max(1, len(rows)), 4), "rows": rows}


def run_naive_oracle(cases: list[dict], *, budget_tokens: int = 16384) -> dict:
    rows = []
    for case in cases:
        started = time.time()
        out = long_context.naive_truncation_answer(case, budget_tokens=budget_tokens)
        scored = bonsai_bench.evaluate(mind_store.create()["mind_id"], case, out["answer"])
        retrieval = {"citation_recall": 1.0 if all(c in out["answer"] for c in
                                                   ([case.get("answer_key", {}).get("citation")]
                                                    if isinstance(case.get("answer_key", {}).get("citation"), str)
                                                    else case.get("answer_key", {}).get("citation") or [])) else 0.0}
        rows.append({
            "case": case["id"],
            "family": case["family"],
            "passed": bool(scored.get("passed")),
            "metrics": scored.get("metrics", {}),
            "retrieval": retrieval,
            "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
            "prompt_tokens_estimate": out["prompt_tokens_estimate"],
            "included_turns": out["included_turns"],
            "total_turns": out["total_turns"],
            "truncated": out["truncated"],
            "wall_s": round(time.time() - started, 2),
            "answer": out["answer"][:300],
        })
    passed = sum(1 for r in rows if r["passed"])
    return {"lane": "naive_truncation_oracle", "total": len(rows),
            "passed": passed, "rate": round(passed / max(1, len(rows)), 4),
            "rows": rows}


def summarize_live(runs: list[dict]) -> list[dict]:
    return [{"lane": r["lane"], "passed": r["passed"], "total": r["total"],
             "rate": r["rate"],
             "prompt_tokens": sum((row.get("usage") or {}).get("prompt_tokens", 0)
                                  for row in r["rows"]),
             "completion_tokens": sum((row.get("usage") or {}).get("completion_tokens", 0)
                                      for row in r["rows"]),
             "wall_s": round(sum(row.get("wall_s", 0) for row in r["rows"]), 2)}
            for r in runs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--target-tokens", type=int, default=500_000)
    ap.add_argument("--budget-tokens", type=int, default=16384)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "long_corpus_experiment.json")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--followup-modes", nargs="*", default=["none", "lazy", "gbnf"],
                    choices=["none", "lazy", "gbnf"])
    a = ap.parse_args()
    engine_url = a.engine_url or f"http://127.0.0.1:{a.port}/v1"

    cases = build_corpus_cases(a.seed, target_tokens=a.target_tokens)
    stamp = int(time.time())
    oracle = run_evidence_first_oracle(
        cases, base_mind=f"long-corpus-evidence-{a.seed}-{stamp}",
        engine_url=engine_url, lane="deterministic")
    manifest = {
        "generated": stamp,
        "seed": a.seed,
        "target_tokens": a.target_tokens,
        "budget_tokens": a.budget_tokens,
        "bench_manifest": bonsai_bench.manifest(cases),
        "corpus_tokens_estimate": {c["id"]: c.get("corpus_tokens_estimate") for c in cases},
        "evidence_first_oracle": oracle,
        "naive_oracle": run_naive_oracle(cases, budget_tokens=a.budget_tokens),
    }
    if a.live:
        runs = []
        for mode in a.followup_modes:
            runs.append(run_model_lane(
                cases, port=a.port, followup_mode=mode,
                base_mind=f"long-corpus-live-{a.seed}-{stamp}-{mode}",
                lane=a.lane, engine_url=engine_url))
        manifest["live_model"] = summarize_live(runs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "bench_sha256": manifest["bench_manifest"]["sha256"],
        "corpus_tokens_estimate": manifest["corpus_tokens_estimate"],
        "evidence_first_oracle": {k: manifest["evidence_first_oracle"][k]
                                  for k in ("total", "passed", "rate")},
        "naive_oracle": {k: manifest["naive_oracle"][k]
                         for k in ("total", "passed", "rate")},
        "live_model": manifest.get("live_model"),
        "rows": [
            {"case": e["case"],
             "evidence": e["passed"],
             "naive": n["passed"],
             "citation_recall": e["retrieval"]["citation_recall"],
             "evidence_prompt_tokens": e["prompt_tokens_estimate"],
             "naive_prompt_tokens": n["prompt_tokens_estimate"],
             "evidence_wall_s": e["wall_s"],
             "naive_wall_s": n["wall_s"]}
            for e, n in zip(manifest["evidence_first_oracle"]["rows"],
                            manifest["naive_oracle"]["rows"])
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
