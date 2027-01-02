#!/usr/bin/env python3
"""E2 self-structuring state over a long episode.

Compares static raw-ingest chunk digests against a self-structuring pass that
promotes high-signal fact lines to L1 rows and merges duplicate navigation
digests. Metrics are retrieval precision and artificial-context desk size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import bonsai_bench, config, long_context, mind_store, tokens  # noqa: E402

DEFAULT_SEED = 20270114
_HIGH_SIGNAL = re.compile(
    r"\b(?:record|update|current|terminal|route|routes|holds|pin)\b|"
    r"\b[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*\b", re.I)
_VALUE = re.compile(r"\b(?:[0-9]{2,}|[a-z]{4,})\b", re.I)


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5
                              ).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _case(seed: int) -> dict:
    return bonsai_bench.n1_needle(seed, facts=10, filler_turns=1000,
                                  index=0, scale_hint=24)


def _promote_facts(mind: str) -> int:
    with mind_store._Conn(mind) as con:
        rows = [dict(r) for r in con.execute(
            "SELECT ext_id, text FROM events ORDER BY event_id ASC").fetchall()]
    promoted = 0
    seen = set()
    for row in rows:
        text = row.get("text") or ""
        marker = re.search(r"\[(EP:[0-9]+)\]", text)
        ext = marker.group(1) if marker else row.get("ext_id")
        line = " ".join(text.replace(f"[{ext}]", "").split())
        if not line or not _HIGH_SIGNAL.search(line) or not _VALUE.search(line):
            continue
        key = hashlib.sha256((ext + "|" + line).encode("utf-8")).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        res = mind_store.memory_add(
            mind, tier="L1", kind="promoted_fact", text=line,
            salience=2.2, source_event=ext,
            metadata={"lane": "self_structuring", "key": key})
        promoted += 1 if res.get("ok") else 0
    return promoted


def _merge_duplicate_digests(mind: str) -> int:
    with mind_store._Conn(mind) as con:
        rows = [dict(r) for r in con.execute(
            "SELECT item_id, text FROM memory_items WHERE kind='chunk_digest'"
            " AND archived=0 ORDER BY item_id ASC").fetchall()]
    by_text = {}
    merged = 0
    for row in rows:
        h = hashlib.sha256((row.get("text") or "").encode("utf-8")).hexdigest()
        keep = by_text.get(h)
        if keep:
            con = None
            with mind_store._Conn(mind) as db:
                db.execute("UPDATE memory_items SET archived=1 WHERE item_id=?",
                           (row["item_id"],))
            merged += 1
        else:
            by_text[h] = row["item_id"]
    return merged


def measure(mind: str, case: dict, label: str, *, engine: bool = False) -> dict:
    question = case["question"]
    retrieved = long_context.multi_query_retrieve(mind, question, limit=64)
    retrieval = long_context.evaluate_retrieval(case, retrieved)
    required = set(retrieval.get("required") or [])
    surfaced = set(retrieval.get("surfaced") or [])
    precision = len(required & surfaced) / max(1, len(surfaced))
    req = long_context.final_answer_request(mind, case, limit=24)
    desk_size = tokens.estimate_messages_tokens(req["messages"])
    return {
        "policy": label,
        "retrieval": retrieval,
        "retrieval_precision": round(precision, 4),
        "desk_prompt_tokens_estimate": desk_size,
        "memory_counts": long_context.summarize_counts(mind),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "e2_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "self_structuring_state.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    config.HOME = Path(a.home)
    run_id = str(int(time.time()))
    case = _case(a.seed)
    static_mind = mind_store.create(f"e2-static-{a.seed}-{run_id}")["mind_id"]
    dyn_mind = mind_store.create(f"e2-dynamic-{a.seed}-{run_id}")["mind_id"]
    bonsai_bench.ingest_case(static_mind, case, mode="raw")
    bonsai_bench.ingest_case(dyn_mind, case, mode="raw")
    promoted = _promote_facts(dyn_mind)
    merged = _merge_duplicate_digests(dyn_mind)
    long_context.prime(dyn_mind)
    static = measure(static_mind, case, "static")
    dynamic = measure(dyn_mind, case, "self_structuring")
    kept = (dynamic["retrieval_precision"] >= static["retrieval_precision"] and
            dynamic["desk_prompt_tokens_estimate"] <= static["desk_prompt_tokens_estimate"] * 1.10)
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "case": case["id"],
        "promoted_facts": promoted,
        "merged_digests": merged,
        "static": static,
        "dynamic": dynamic,
        "verdict": "kept" if kept else "killed",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "out": str(a.out),
        "promoted_facts": promoted,
        "merged_digests": merged,
        "static": {k: static[k] for k in ("retrieval_precision", "desk_prompt_tokens_estimate")},
        "dynamic": {k: dynamic[k] for k in ("retrieval_precision", "desk_prompt_tokens_estimate")},
        "verdict": payload["verdict"],
    }, indent=2, sort_keys=True))
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
