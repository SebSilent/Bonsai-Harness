#!/usr/bin/env python3
"""Run live long-context model attempts over the emulation lane.

This is separate from the deterministic oracle experiment. It asks the served
model to answer long-context bench cases after the harness has primed chunk
digests and paged retrieved evidence into the desk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, c1, config, long_context, mind_store  # noqa: E402
from scripts.long_context_experiment import build_long_cases  # noqa: E402

GRAMMAR_FILES = {
    "lazy": Path(os.environ.get("BONSAI_C1_LAZY_GRAMMAR") or c1._grammar_path()),
    "gbnf": Path(os.environ.get("BONSAI_C1_WIRE_GRAMMAR") or c1.wire_grammar_path()),
}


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
    return mind_store.create(f"{base}.model.{safe}")["mind_id"]


def _post_chat(port: int, messages: list[dict], *, mode: str,
               max_tokens: int = 320) -> dict:
    import httpx
    body = {
        "messages": messages,
        "model": config.ENGINE_NAME or "bonsai",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if mode in GRAMMAR_FILES:
        body["grammar"] = GRAMMAR_FILES[mode].read_text(encoding="utf-8")
        if mode == "lazy":
            body["grammar_lazy"] = True
            body["grammar_triggers"] = ["[DIRECTIVES]", "[DELTA]"]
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


def _grammar_mode(followup_mode: str) -> str:
    if followup_mode == "lazy":
        return "lazy"
    if followup_mode == "gbnf":
        return "wire"
    return "plain"


def run_model_lane(cases: list[dict], *, port: int, followup_mode: str,
                   base_mind: str, lane: str = "c1",
                   engine_url: str | None = None) -> dict:
    engine_url = engine_url or f"http://127.0.0.1:{port}/v1"
    lane_fp = c1.served_fingerprint(
        engine_url, expect_adapter=(lane == "c1"),
        grammar_mode=_grammar_mode(followup_mode), lane=lane)
    rows = []
    for case in cases:
        started = time.time()
        mind = _sub_mind(base_mind, case["id"])
        ingest = bonsai_bench.ingest_case(mind, case, mode="raw")
        final_request = long_context.final_answer_request(mind, case)
        messages = final_request["messages"]
        try:
            out = _post_chat(port, messages, mode=final_request["mode"])
            raw_reply = out["reply"]
            usage = out["usage"]
        except Exception as exc:  # noqa: BLE001
            raw_reply = ""
            usage = {"error": f"{type(exc).__name__}: {exc}"}
        retrieved = long_context.multi_query_retrieve(mind, case["question"], limit=12)
        retrieval = long_context.evaluate_retrieval(case, retrieved)
        reply = long_context.augment_citations(case, raw_reply, retrieved)
        scored_pair = bonsai_bench.score_live_reply(mind, case, raw_reply, reply)
        scored = scored_pair["model_only"]
        augmented_scored = scored_pair["augmented"]
        safe = long_context.safe_followup(case, reply)
        followup = None
        if safe and followup_mode in GRAMMAR_FILES:
            followup_messages = long_context.protocol_followup_messages(
                mind, case, reply)
            try:
                followup = _post_chat(port, followup_messages,
                                      mode=followup_mode, max_tokens=160)
            except Exception as exc:  # noqa: BLE001
                followup = {"error": f"{type(exc).__name__}: {exc}"}
        rows.append({
            "case": case["id"],
            "family": case["family"],
            "mode": f"evidence_first+{followup_mode}",
            "ingest": ingest["mode"],
            "model_fingerprint": lane_fp,
            "passed": bool(scored.get("passed")),
            "metrics": scored.get("metrics", {}),
            "scoring": {"model_only": scored, "augmented": augmented_scored},
            "retrieval": retrieval,
            "followup_safe": safe,
            "followup": followup,
            "request_messages": messages,
            "retrieved": retrieved,
            "raw_reply": raw_reply,
            "augmented_reply": reply,
            "raw_reply_len": len(raw_reply),
            "reply_len": len(reply),
            "usage": usage,
            "wall_s": round(time.time() - started, 2),
        })
    passed = sum(1 for r in rows if r["passed"])
    followups = sum(1 for r in rows if r.get("followup"))
    return {"lane": f"{lane}_evidence_first_{followup_mode}",
            "model_fingerprint": lane_fp,
            "total": len(rows), "passed": passed, "followups": followups,
            "rate": round(passed / max(1, len(rows)), 4), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine-url", default="")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--followup-modes", nargs="*", default=["none", "lazy", "gbnf"],
                    choices=["none", "lazy", "gbnf"])
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "long_context_model_experiment.json")
    a = ap.parse_args()
    engine_url = a.engine_url or f"http://127.0.0.1:{a.port}/v1"

    cases = build_long_cases(a.seed)
    base_mind = f"long-model-{a.seed}-{int(time.time())}"
    runs = []
    for mode in a.followup_modes:
        runs.append(run_model_lane(cases, port=a.port, followup_mode=mode,
                                   base_mind=f"{base_mind}-{mode}",
                                   lane=a.lane, engine_url=engine_url))
    manifest = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprints": {r["lane"]: r["model_fingerprint"] for r in runs},
        "bench_manifest": bonsai_bench.manifest(cases),
        "runs": runs,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"out": str(a.out),
                      "runs": [{"mode": r["lane"], "passed": r["passed"],
                                "total": r["total"]} for r in runs]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
