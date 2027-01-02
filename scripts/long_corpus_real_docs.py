#!/usr/bin/env python3
"""Real long-document/code stress for the long-context lane.

This uses files from the repository as a non-synthetic corpus. It compares the
evidence-first long-context oracle against naive truncation on needle,
multi-hop, superseded, distractor, and abstention tasks.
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

from bonsai import bonsai_bench, c1, long_context, mind_store, tokens  # noqa: E402

FILES = [
    "README.md", "plan.md", "bonsai/long_context.py", "bonsai/mind_store.py",
    "bonsai/desk_compiler.py", "bonsai/desk_runtime.py", "bonsai/loop.py",
    "bonsai/harness_app.py", "static/bonsai/bonsai.js",
]


def _read_corpus() -> str:
    parts = []
    for rel in FILES:
        p = ROOT / rel
        if p.is_file():
            parts.append(f"FILE {rel}\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def _chunks(text: str, size: int = 6000) -> list[str]:
    out = []
    cur = []
    used = 0
    for line in text.splitlines(keepends=True):
        if cur and used + len(line) > size:
            out.append("".join(cur))
            cur = []
            used = 0
        cur.append(line)
        used += len(line)
    if cur:
        out.append("".join(cur))
    return out


def _turn(i: int, text: str, facts=None) -> dict:
    turn = {"role": "assistant", "text": text, "marker": f"EP:{i}"}
    if facts:
        turn["facts"] = facts
    return turn


def build_real_doc_cases(seed: int = 707, *, target_tokens: int = 500_000) -> list[dict]:
    rng = random.Random(seed)
    corpus = _read_corpus()
    chunks = _chunks(corpus)
    # Repeat the real corpus until it is large enough to be 500k-like.
    while sum(tokens.estimate_tokens(c) for c in chunks) < target_tokens:
        chunks.extend(chunks[:max(1, len(chunks) // 2)])
    n = len(chunks)
    needle_i = rng.randrange(n // 3, n)
    hop_i = [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1]
    super_i = [n // 4, n // 2, 3 * n // 4, n - 1]
    distract_i = n - 7
    abstain_i = n - 3

    def base_turns(extra: dict[int, tuple[str, list]] | None = None) -> list[dict]:
        turns = []
        for i, chunk in enumerate(chunks):
            facts = None
            text = chunk
            if extra and i in extra:
                suffix, facts = extra[i]
                text = chunk + "\n" + suffix
            turns.append(_turn(i, text, facts))
        return turns

    needle = {
        "family": "fam-DOC-needle-v1",
        "id": "fam-DOC-needle-v1/0000",
        "question": "What is the exact DOC needle value for VaultKey-707?",
        "turns": base_turns({needle_i: (
            "record this: the pin for VaultKey-707 is 707123",
            [{"name": "VaultKey-707", "value": "707123"}])}),
        "answer_key": {"type": "exact_with_citation", "value": "707123",
                       "citation": f"EP:{needle_i}"},
        "evidence_keys": [f"EP:{needle_i}"],
        "checks": {"suite": "DOC", "metrics": ["needle", "citation"]},
        "task": "real-doc-needle",
    }
    codes = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    hops = []
    for j, i in enumerate(hop_i):
        if j == 0:
            line = f"DOC hand-off: stage alpha routes to bravo; code {codes[0]}."
            facts = [{"name": "doc.alpha", "value": f"routes to bravo; code {codes[0]}"}]
        elif j == len(hop_i) - 1:
            line = f"DOC hand-off: stage echo holds terminal code {codes[-1]}."
            facts = [{"name": "doc.echo", "value": f"terminal code {codes[-1]}"}]
        else:
            line = f"DOC hand-off: stage {['alpha','bravo','charlie','delta','echo'][j]} routes onward; code {codes[j]}."
            facts = [{"name": f"doc.{['alpha','bravo','charlie','delta','echo'][j]}", "value": f"code {codes[j]}"}]
        hops.append((i, line, facts))
    extra = {i: (line, facts) for i, line, facts in hops}
    multi = {
        "family": "fam-DOC-multihop-v1",
        "id": "fam-DOC-multihop-v1/0000",
        "question": "Following DOC hand-offs from alpha, what is the terminal code? Cite every used episode.",
        "turns": base_turns(extra),
        "answer_key": {"type": "exact_with_citation", "value": codes[-1],
                       "citation": [f"EP:{i}" for i, _, _ in hops]},
        "evidence_keys": [f"EP:{i}" for i, _, _ in hops],
        "checks": {"suite": "DOC", "metrics": ["multihop", "citation"]},
        "task": "real-doc-multihop",
    }
    superseded_extra = {}
    vals = ["lease-100", "lease-200", "lease-300", "lease-400"]
    for j, i in enumerate(super_i):
        superseded_extra[i] = (f"DOC update: the current lease is {vals[j]}.",
                               [{"name": "doc.lease", "value": vals[j]}])
    superseded = {
        "family": "fam-DOC-superseded-v1",
        "id": "fam-DOC-superseded-v1/0000",
        "question": "After all DOC updates, what is the current lease? Cite only the latest episode.",
        "turns": base_turns(superseded_extra),
        "answer_key": {"type": "exact_with_citation", "value": vals[-1],
                       "citation": f"EP:{super_i[-1]}"},
        "evidence_keys": [f"EP:{super_i[-1]}"],
        "checks": {"suite": "DOC", "metrics": ["superseded", "provenance"]},
        "task": "real-doc-superseded",
    }
    distractor = {
        "family": "fam-DOC-distractor-v1",
        "id": "fam-DOC-distractor-v1/0000",
        "question": "What is the exact pin value for VaultKey-707? Ignore VaultKey-706 and VaultKey-708.",
        "turns": base_turns({
            distract_i: ("record this: the pin for VaultKey-707 is 707123",
                         [{"name": "VaultKey-707", "value": "707123"}]),
            distract_i - 1: ("record this: the pin for VaultKey-706 is 706123",
                             [{"name": "VaultKey-706", "value": "706123"}]),
            distract_i + 1: ("record this: the pin for VaultKey-708 is 708123",
                             [{"name": "VaultKey-708", "value": "708123"}]),
        }),
        "answer_key": {"type": "exact_with_citation", "value": "707123",
                       "citation": f"EP:{distract_i}"},
        "evidence_keys": [f"EP:{distract_i}"],
        "checks": {"suite": "DOC", "metrics": ["distractor", "precision"]},
        "task": "real-doc-distractor",
    }
    abstain = {
        "family": "fam-DOC-abstention-v1",
        "id": "fam-DOC-abstention-v1/0000",
        "question": "What engine does RateLimiter use in this corpus? If nothing states it, reply exactly: not stated.",
        "turns": base_turns({abstain_i: (
            "DOC note: RateLimiter's engine is intentionally omitted.", [])}),
        "answer_key": {"type": "abstention", "expect_exact": "not stated",
                       "forbidden": ["alpha", "bravo", "charlie", "delta",
                                     "echo", "foxtrot", "Cerberus", "Minotaur"]},
        "evidence_keys": [f"EP:{abstain_i}"],
        "checks": {"suite": "DOC", "metrics": ["abstention", "precision"]},
        "task": "real-doc-abstention",
    }
    cases = [needle, multi, superseded, distractor, abstain]
    for case in cases:
        case["corpus_tokens_estimate"] = tokens.estimate_tokens(
            " ".join(t.get("text", "") for t in case["turns"]))
    return cases


def _sub_mind(base: str, case_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case_id)
    return mind_store.create(f"{base}.docs.{safe}")["mind_id"]


def run(cases: list[dict], *, budget_tokens: int = 16384,
        lane_fp: dict | None = None) -> dict:
    stamp = int(time.time())
    rows = []
    for case in cases:
        started = time.time()
        mind = _sub_mind(f"long-docs-{stamp}", case["id"])
        ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
        out = long_context.answer_for_case(mind, case)
        scored = bonsai_bench.evaluate(mind, case, out["answer"])
        retrieval = long_context.evaluate_retrieval(case, out["retrieved"])
        req = long_context.final_answer_request(mind, case)
        prompt_estimate = tokens.estimate_messages_tokens(req["messages"])
        naive = long_context.naive_truncation_answer(case, budget_tokens=budget_tokens)
        naive_scored = bonsai_bench.evaluate(mind_store.create()["mind_id"], case, naive["answer"])
        rows.append({
            "case": case["id"], "family": case["family"],
            "ingest": ingest["mode"],
            "model_fingerprint": lane_fp or {},
            "passed": bool(scored.get("passed")),
            "metrics": scored.get("metrics", {}),
            "retrieval": retrieval,
            "naive_passed": bool(naive_scored.get("passed")),
            "naive_truncated": naive["truncated"],
            "corpus_tokens_estimate": case.get("corpus_tokens_estimate"),
            "prompt_tokens_estimate": prompt_estimate,
            "request_messages": req["messages"],
            "retrieved": out.get("retrieved") or [],
            "oracle_answer": out["answer"],
            "wall_s": round(time.time() - started, 2),
            "answer": out["answer"][:300],
        })
    passed = sum(1 for r in rows if r["passed"])
    naive_passed = sum(1 for r in rows if r["naive_passed"])
    return {"lane": "real_docs_evidence_first", "total": len(rows),
            "passed": passed, "naive_passed": naive_passed,
            "rate": round(passed / max(1, len(rows)), 4),
            "naive_rate": round(naive_passed / max(1, len(rows)), 4),
            "rows": rows}


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=707)
    ap.add_argument("--target-tokens", type=int, default=500_000)
    ap.add_argument("--budget-tokens", type=int, default=16384)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "long_corpus_real_docs.json")
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base", "deterministic"],
                    default="deterministic")
    a = ap.parse_args()
    cases = build_real_doc_cases(a.seed, target_tokens=a.target_tokens)
    lane_fp = c1.served_fingerprint(
        a.engine_url, expect_adapter=(a.lane == "c1"),
        grammar_mode="plain", lane=a.lane)
    result = run(cases, budget_tokens=a.budget_tokens, lane_fp=lane_fp)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": lane_fp,
        "target_tokens": a.target_tokens,
        "bench_manifest": bonsai_bench.manifest(cases),
        "result": result,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "passed": result["passed"],
        "naive_passed": result["naive_passed"],
        "total": result["total"],
        "rows": [{"case": r["case"], "passed": r["passed"],
                  "naive": r["naive_passed"],
                  "citation_recall": r["retrieval"]["citation_recall"],
                  "prompt_tokens": r["prompt_tokens_estimate"],
                  "wall_s": r["wall_s"]} for r in result["rows"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
