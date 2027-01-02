#!/usr/bin/env python3
"""Run the long-context emulation experiment against heldout bench cases.

The experiment is deliberately split:

* deterministic harness lane: chunk digests + retrieval + multi-hop search;
* protocol grammar baselines: existing C1/base M-003 manifests are summarized
  so the long-context lane is not compared to nothing.

Raw outputs go under `eval-artifacts/`, which is ignored by Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, config, long_context, mind_store  # noqa: E402
from bonsai import c1 as c1_lane  # noqa: E402


def _git_commit() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5)
        return proc.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _sub_mind(base: str, case_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case_id)
    return mind_store.create(f"{base}.lc.{safe}")["mind_id"]


def build_long_cases(seed: int) -> list[dict]:
    """Heldout long-context cases: needle, horizon pair, multi-hop, stress."""
    n1 = bonsai_bench.n1_needle(seed, facts=12, filler_turns=4200,
                                index=0, scale_hint=60)
    n4 = bonsai_bench.n4_horizon_pair(seed, index=0, short_filler=80,
                                      long_filler=1200)
    n2 = bonsai_bench.n2_multihop(seed, index=0, hops=4)
    n9 = bonsai_bench.n9_long_multihop(seed, index=0, hops=6,
                                       filler_turns=1200, scale_hint=20)
    n10 = bonsai_bench.n10_long_adversarial(seed, index=0,
                                            filler_turns=1200,
                                            distractors=24, scale_hint=20)
    n11 = bonsai_bench.n11_long_branch_chain(seed, index=0, hops=8,
                                             filler_turns=1800, scale_hint=24)
    n12 = bonsai_bench.n12_long_superseded(seed, index=0, updates=12,
                                           filler_turns=1800, scale_hint=24)
    n13 = bonsai_bench.n13_long_near_duplicate(seed, index=0, entities=40,
                                               filler_turns=1800, scale_hint=24)
    n14 = bonsai_bench.n14_long_injection(seed, index=0, distractors=24,
                                          filler_turns=1800, scale_hint=24)
    # N4 is a pair object; grade its short and long halves as separate cases.
    short = dict(n4["short"])
    long_case = dict(n4["long"])
    short["id"] = f"{n4['id']}/short"
    long_case["id"] = f"{n4['id']}/long"
    return [n1, short, long_case, n2, n9, n10, n11, n12, n13, n14]


def run_long_lane(cases: list[dict], *, base_mind: str = "",
                  engine_url: str = "", lane: str = "deterministic") -> dict:
    base_mind = base_mind or f"long-exp-{int(time.time())}"
    lane_fp = c1_lane.served_fingerprint(
        engine_url, expect_adapter=(lane == "c1"),
        grammar_mode="plain", lane=lane)
    rows = []
    for case in cases:
        started = time.time()
        mind = _sub_mind(base_mind, case["id"])
        ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
        out = long_context.answer_for_case(mind, case)
        scored = bonsai_bench.evaluate(mind, case, out["answer"],
                                       model_fingerprint=lane_fp)
        retrieval = long_context.evaluate_retrieval(case, out["retrieved"])
        req = long_context.final_answer_request(mind, case)
        rows.append({
            "case": case["id"],
            "family": case["family"],
            "ingest": ingest["mode"],
            "model_fingerprint": lane_fp,
            "passed": bool(scored.get("passed")),
            "metrics": scored.get("metrics", {}),
            "retrieval": retrieval,
            "request_messages": req["messages"],
            "retrieved": out.get("retrieved") or [],
            "oracle_answer": out["answer"],
            "answer": out["answer"][:500],
            "search_status": out["search"]["search"].get("status"),
            "wall_s": round(time.time() - started, 2),
            "counts": long_context.summarize_counts(mind),
        })
    passed = sum(1 for r in rows if r["passed"])
    return {
        "lane": f"long_context_oracle_{lane}",
        "model_fingerprint": lane_fp,
        "total": len(rows),
        "passed": passed,
        "rate": round(passed / max(1, len(rows)), 4),
        "rows": rows,
    }


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def summarize_protocol_baselines(paths: list[Path]) -> dict:
    out = {}
    for path in paths:
        data = _load_json(path)
        if not data:
            continue
        runs = data.get("runs") or []
        out[path.name] = [
            {"mode": r.get("mode"), "passed": r.get("passed"),
             "cases": r.get("cases"), "failure_totals": r.get("failure_totals")}
            for r in runs
        ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base", "deterministic"],
                    default="deterministic")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "long_context_experiment.json")
    ap.add_argument("--baseline", action="append", type=Path, default=[
        ROOT / "eval-artifacts" / "p1_matrix_c1_nmax1.json",
        ROOT / "eval-artifacts" / "p1_matrix_base.json",
    ])
    a = ap.parse_args()

    cases = build_long_cases(a.seed)
    long_lane = run_long_lane(cases, base_mind=f"long-exp-{a.seed}-{int(time.time())}",
                              engine_url=a.engine_url, lane=a.lane)
    manifest = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "bench_manifest": bonsai_bench.manifest(cases),
        "model_fingerprint": long_lane["model_fingerprint"],
        "long_lane": long_lane,
        "protocol_baselines": summarize_protocol_baselines(a.baseline),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "bench_sha256": manifest["bench_manifest"]["sha256"],
        "long_lane": {k: manifest["long_lane"][k] for k in ("total", "passed", "rate")},
        "rows": [{"case": r["case"], "passed": r["passed"],
                  "citation_recall": r["retrieval"]["citation_recall"]}
                 for r in manifest["long_lane"]["rows"]],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
