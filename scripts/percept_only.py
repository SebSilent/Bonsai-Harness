#!/usr/bin/env python3
"""Percept-only retrieval experiment.

The first prompt contains the question and addressable stubs only, no expanded
state. The model must emit FOCUS directives; each hop expands requested refs
and recompiles a bounded prompt. The experiment measures hops-to-answer and
convergence.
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

from bonsai import c1, config, desk_runtime, mind_store, tokens  # noqa: E402

DEFAULT_SEED = 20270109
MAX_HOPS = 4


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


def _seed_items(mind: str, seed: int) -> tuple[str, str, str]:
    # Deterministic small archive. The target fact is deliberately not first.
    names = ["Aster", "Basalt", "Cinder", "Dovetail", "Ember"]
    value = f"{(seed % 899) + 100}"
    target = names[3]
    for i, name in enumerate(names):
        text = (f"record this: the pin for {name} is {(seed + i * 17) % 900 + 100}"
                if name != target else f"record this: the pin for {name} is {value}")
        res = mind_store.memory_add(
            mind, tier="L1", kind="fact", text=text, salience=1.0 + i / 10,
            source_event=f"EP:{i}")
        if name == target:
            marker = f"EP:{i}"
    return target, value, marker


def _stub_prompt(question: str, stubs: list[str]) -> list[dict]:
    system = ("Answer from retrieved evidence only. You may request pages with "
              "FOCUS mem:<id> DEPTH full. When ready, give the exact value and "
              "cite the EP marker.")
    user = ("Question: " + question + "\n\nAvailable stubs:\n" +
            "\n".join(stubs) + "\n\nEmit FOCUS lines or answer.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _expanded_prompt(question: str, expanded: dict[str, str],
                     stubs: list[str]) -> list[dict]:
    system = ("Answer from retrieved evidence only. Give the exact value and "
              "cite the EP marker.")
    evidence = "\n\n".join(expanded.values())
    user = ("Question: " + question + "\n\nEvidence:\n" + evidence +
            "\n\nRemaining stubs:\n" + "\n".join(stubs))
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _focus_refs(reply: str) -> list[str]:
    refs = []
    for line in reply.splitlines():
        m = re.search(r"(?:\[?FOCUS\]?)\s+(mem:[A-Za-z0-9_-]+)(?:\s+DEPTH\s+\w+)?", line, re.I)
        if m:
            refs.append(m.group(1))
    return refs[:4]


def run(seed: int, *, engine_url: str, home: str, run_id: str,
        fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    mind = mind_store.create(f"percept-only-{seed}-{run_id}")["mind_id"]
    target, value, marker = _seed_items(mind, seed)
    question = f"What is the exact pin value for {target}, and which EP recorded it?"
    with mind_store._Conn(mind) as con:
        rows = con.execute("SELECT item_id, tier, text FROM memory_items"
                           " WHERE archived=0 ORDER BY salience DESC").fetchall()
    stubs = [f"STUB mem:{r['item_id']} TIER {r['tier']} SUM {r['text'][:60]}"
             for r in rows]
    expanded: dict[str, str] = {}
    hops = []
    final_reply = ""
    passed = False
    extra = ""
    for hop in range(MAX_HOPS):
        messages = (_stub_prompt(question, stubs) if not expanded
                    else _expanded_prompt(question, expanded, stubs))
        if extra and messages:
            messages[-1]["content"] += extra
        estimate = tokens.estimate_messages_tokens(messages)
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
        refs = _focus_refs(reply)
        for ref in refs:
            block, _tier = desk_runtime.expand_ref(mind, ref, "full")[:2]
            expanded[ref] = block
        scored_value = value.lower() in reply.lower()
        scored_citation = marker.lower() in reply.lower()
        row = {
            "hop": hop,
            "status": status,
            "error": error,
            "prompt_tokens_estimate": estimate,
            "prompt_tokens_actual": usage.get("prompt_tokens"),
            "focus_refs": refs,
            "reply": reply,
            "value_present": scored_value,
            "citation_present": scored_citation,
            "passed": bool(scored_value and scored_citation),
        }
        hops.append(row)
        final_reply = reply
        if row["passed"]:
            passed = True
            break
        if scored_value and not scored_citation:
            extra = "\n\nCite the exact EP marker from the evidence."
        elif not refs and not expanded:
            extra = "\n\nFOCUS a mem: stub before answering."
        else:
            extra = ""
        if not refs and not expanded and not scored_value:
            break
    return {
        "seed": seed,
        "mind": mind,
        "target": target,
        "value": value,
        "marker": marker,
        "max_hops": MAX_HOPS,
        "passed": passed,
        "hops_used": len(hops),
        "final_reply": final_reply,
        "hops": hops,
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
        "verdict": "kept" if passed else "killed",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "percept_only_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "percept_only.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    row = run(a.seed, engine_url=a.engine_url, home=a.home,
              run_id=str(int(time.time())), fingerprint=fingerprint)
    payload = {
        "generated": int(time.time()),
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "result": row,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if row.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
