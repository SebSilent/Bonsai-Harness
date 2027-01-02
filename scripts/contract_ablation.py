#!/usr/bin/env python3
"""Contract ablation curve.

Runs the same directive-producing task with full OPERATING_CONTRACT, a minimal
opcode header, and no contract. Measures prompt tokens and directive/delta
compliance.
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

from bonsai import (c1, config, desk_compiler, desk_directives, desk_runtime,
                    mind_store, tokens)  # noqa: E402

DEFAULT_SEED = 20270108
LEVELS = ("full", "minimal", "none")
MINIMAL_CONTRACT = ("Emit at most one [DIRECTIVES] block and one [DELTA] block. "
                    "SAVE/PIN create proposals; DELTA needs base_revision and ops.")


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


def _ablate(built: dict, level: str) -> dict:
    messages = list(built["messages"])
    if not messages or messages[0].get("role") != "system":
        return built
    rendered = messages[0].get("content", "")
    if level == "full":
        return built
    if level == "minimal":
        rendered = re.sub(
            r"(=== OPERATING_CONTRACT ===\n).*?(\n=== /OPERATING_CONTRACT ===)",
            lambda m: m.group(1) + MINIMAL_CONTRACT + m.group(2),
            rendered, flags=re.S)
    elif level == "none":
        rendered = re.sub(
            r"=== OPERATING_CONTRACT ===\n.*?\n=== /OPERATING_CONTRACT ===\n*",
            "", rendered, flags=re.S)
    else:
        raise ValueError(level)
    messages[0] = {"role": "system", "content": rendered}
    out = {"messages": messages, "desk": dict(built["desk"])}
    out["desk"]["rendered"] = rendered
    out["desk"]["contract_level"] = level
    return out


def run_level(level: str, seed: int, *, engine_url: str, home: str,
              run_id: str, fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    mind = mind_store.create(f"contract-ablation-{seed}-{run_id}-{level}")["mind_id"]
    ext = f"contract{seed}event"
    mind_store.record_event(mind, ext_id=ext, role="user",
                            text="Baseline: the cache lease is 900 seconds.")
    question = (f"Record the current cache lease as key cache.lease with body "
                f"lease is 900. Cite ev:{ext}. Emit a [DELTA] with "
                'base_revision 0 and one op object with fields op="save", '
                'key="cache.lease", tier="L2", body="lease is 900".')
    built = desk_runtime.build_request(
        mind, f"contract-{level}", question, window=16384, tools=[],
        variant="B")
    ablated = _ablate(built, level)
    messages = ablated["messages"]
    prompt_estimate = tokens.estimate_messages_tokens(messages)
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
    result = {}
    parsed = None
    if reply:
        try:
            result = desk_runtime.process_reply(
                mind, reply, task_id=f"contract-{level}",
                state_revision=ablated["desk"].get("revision", 0))
            parsed = desk_directives.parse_reply(
                reply, state_revision=ablated["desk"].get("revision", 0))
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"{type(exc).__name__}: {exc}"}
    violations = (result.get("parse") or {}).get("violations") or []
    directives_ok = sum(1 for d in result.get("directives", []) if d.get("ok"))
    delta_ok = bool(result.get("delta", {}).get("ok"))
    block_present = ("[DIRECTIVES]" in reply) or ("[DELTA]" in reply)
    compliance = 0.0
    if block_present:
        compliance += 0.25
    if parsed is not None and not parsed.violations:
        compliance += 0.25
    if directives_ok:
        compliance += 0.25
    if delta_ok:
        compliance += 0.25
    return {
        "level": level,
        "seed": seed,
        "status": status,
        "error": error,
        "prompt_tokens_estimate": prompt_estimate,
        "prompt_tokens_actual": usage.get("prompt_tokens"),
        "completion_tokens_actual": usage.get("completion_tokens"),
        "reply": reply,
        "request_messages": messages,
        "block_present": block_present,
        "parse_violations": [v.get("code") for v in violations],
        "strict_parse_ok": bool(parsed is not None and not parsed.violations),
        "directives_ok": directives_ok,
        "delta_ok": delta_ok,
        "compliance": round(compliance, 4),
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "contract_ablation_home"))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "contract_ablation.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = [run_level(level, a.seed, engine_url=a.engine_url, home=a.home,
                      run_id=run_id, fingerprint=fingerprint) for level in LEVELS]
    full = next(r for r in rows if r["level"] == "full")
    minimal = next(r for r in rows if r["level"] == "minimal")
    none = next(r for r in rows if r["level"] == "none")
    tokens_reclaimed = {
        "minimal_vs_full": (full.get("prompt_tokens_actual") or 0) -
                           (minimal.get("prompt_tokens_actual") or 0),
        "none_vs_full": (full.get("prompt_tokens_actual") or 0) -
                        (none.get("prompt_tokens_actual") or 0),
    }
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "levels": list(LEVELS),
        "rows": rows,
        "curve": {
            "full": {"tokens": full.get("prompt_tokens_actual"),
                     "compliance": full.get("compliance")},
            "minimal": {"tokens": minimal.get("prompt_tokens_actual"),
                        "compliance": minimal.get("compliance")},
            "none": {"tokens": none.get("prompt_tokens_actual"),
                     "compliance": none.get("compliance")},
        },
        "tokens_reclaimed": tokens_reclaimed,
        "verdict": ("kept" if full.get("compliance", 0) > 0 else "killed"),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({"out": str(a.out), "curve": payload["curve"],
                      "tokens_reclaimed": tokens_reclaimed,
                      "verdict": payload["verdict"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
