#!/usr/bin/env python3
"""Harvest rejection-free successful RL trajectories from live rollouts.

The reward is verifiable: exact-key task success, accepted directives/deltas,
prompt-token cost, and parse violations. No judge model is used.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bonsai import (bonsai_bench, c1, config, long_context, mind_store, rl_env,
                    tokens)  # noqa: E402

DEFAULT_SEED = 20270111
FAMILIES = ("N1", "N2")
LAMBDA_TOKENS = 0.0005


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


def _case(family: str, seed: int, index: int) -> dict:
    if family == "N1":
        return bonsai_bench.n1_needle(seed + index, facts=4,
                                      filler_turns=30, index=index,
                                      scale_hint=12)
    return bonsai_bench.n2_multihop(seed + index, index=index, hops=4)


def _make_messages(mind: str, case: dict, window: int) -> tuple[list[dict], int]:
    req = long_context.final_answer_request(mind, case, limit=12)
    revision = int(mind_store.revision(mind))
    messages = list(req["messages"])
    if messages:
        messages[-1]["content"] += (
            "\n\nAlso emit exactly one valid [DELTA] block. The JSON must be "
            '{"base_revision": %d, "ops": [{"op": "pin", "key": "answer.value", '
            '"kind": "value", "value": "<answer>"}], "evidence": []}. '
            "Use lowercase key answer.value and integer base_revision." % revision
        )
    return messages, tokens.estimate_messages_tokens(messages)


def _reward_fn(mind_id: str, task: dict, reply: str, result: dict) -> dict:
    scored = bonsai_bench.evaluate(mind_id, task, reply)
    success = bool(scored.get("passed"))
    delta = result.get("delta") or {}
    directives = result.get("directives") or []
    accepted_delta = bool(delta.get("ok"))
    accepted_directives = sum(1 for d in directives if d.get("ok") and not d.get("denied"))
    violations = len((result.get("parse") or {}).get("violations") or [])
    rejected = bool(delta.get("verdict") == "rejected")
    reward = (1.0 if success else 0.0) + (0.5 if accepted_delta or accepted_directives else 0.0)
    reward -= 0.1 * violations
    return {
        "reward": round(reward, 4),
        "success": success,
        "accepted_delta": accepted_delta,
        "accepted_directives": accepted_directives,
        "violations": violations,
        "rejected": rejected,
        "metrics": scored.get("metrics", {}),
        "done": True,
    }


def run_rollout(family: str, seed: int, index: int, *, engine_url: str,
                home: str, run_id: str, window: int, fingerprint: dict) -> dict:
    started = time.time()
    config.HOME = Path(home)
    case = _case(family, seed, index)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "." for ch in case["id"])
    mind = mind_store.create(f"rl-harvest-{seed}-{run_id}-{family}-{index}-{safe}")["mind_id"]
    ingest = bonsai_bench.ingest_case(mind, case, mode="pre-distilled")
    messages, prompt_estimate = _make_messages(mind, case, window)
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
    env = rl_env.RLEnv(mind, case["id"], reward_fn=_reward_fn,
                       window=window, max_steps=1)
    env.reset(seed, case)
    observation, reward, done, info = env.step(reply)
    rd = info.get("reward_data") or {}
    prompt_actual = usage.get("prompt_tokens")
    cost_penalty = LAMBDA_TOKENS * (prompt_actual or prompt_estimate or 0)
    adjusted_reward = round(float(reward) - cost_penalty, 4)
    kept = bool(rd.get("success") and not rd.get("violations") and
                not rd.get("rejected") and
                (rd.get("accepted_delta") or rd.get("accepted_directives")))
    return {
        "family": family,
        "index": index,
        "seed": seed,
        "case": case["id"],
        "status": status,
        "error": error,
        "ingest": ingest["mode"],
        "prompt_tokens_estimate": prompt_estimate,
        "prompt_tokens_actual": prompt_actual,
        "completion_tokens_actual": usage.get("completion_tokens"),
        "reward_raw": reward,
        "cost_penalty": round(cost_penalty, 4),
        "reward": adjusted_reward,
        "success": bool(rd.get("success")),
        "accepted_delta": bool(rd.get("accepted_delta")),
        "accepted_directives": int(rd.get("accepted_directives") or 0),
        "violations": int(rd.get("violations") or 0),
        "rejected": bool(rd.get("rejected")),
        "kept": kept,
        "reply": reply,
        "request_messages": messages,
        "observation": observation,
        "info": {k: v for k, v in info.items() if k != "pipeline_result"},
        "model_fingerprint": fingerprint,
        "wall_s": round(time.time() - started, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "rl_harvest_home"))
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--per-family", type=int, default=4)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "rl_harvest.json")
    ap.add_argument("--card", type=Path,
                    default=ROOT / "docs" / "artifacts" / "rl-data-card.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = []
    for family in FAMILIES:
        for index in range(a.per_family):
            row = run_rollout(family, a.seed, index, engine_url=a.engine_url,
                              home=a.home, run_id=run_id, window=a.window,
                              fingerprint=fingerprint)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in (
                "family", "index", "status", "success", "kept", "reward",
                "prompt_tokens_actual", "wall_s")}, sort_keys=True), flush=True)
    kept = [r for r in rows if r.get("kept")]
    by_family = {}
    for fam in FAMILIES:
        fam_rows = [r for r in rows if r["family"] == fam]
        kept_fam = [r for r in fam_rows if r.get("kept")]
        by_family[fam] = {
            "candidates": len(fam_rows),
            "kept": len(kept_fam),
            "success": sum(1 for r in fam_rows if r.get("success")),
            "acceptance_rate": round(len(kept_fam) / len(fam_rows), 4) if fam_rows else None,
        }
    avg_prompt = ([r["prompt_tokens_actual"] for r in rows
                   if isinstance(r.get("prompt_tokens_actual"), int)] or [0])
    avg_reward = ([r["reward"] for r in rows if isinstance(r.get("reward"), (int, float))] or [0])
    card = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "candidates": len(rows),
        "kept": len(kept),
        "acceptance_rate": round(len(kept) / max(1, len(rows)), 4),
        "family_distribution": by_family,
        "avg_prompt_tokens_actual": round(sum(avg_prompt) / len(avg_prompt), 2),
        "avg_reward": round(sum(avg_reward) / len(avg_reward), 4),
        "lambda_tokens": LAMBDA_TOKENS,
        "reward_terms": ["task_success", "commit_acceptance", "violations",
                         "prompt_tokens"],
        "verdict": "kept" if kept else "killed",
        "training_hardware": "insufficient for bf16 LoRA on 27B model",
        "mode": "rollout-only",
        "trajectories": kept,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.card.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rows": rows, "card": card}, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    a.card.write_text(json.dumps(card, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(json.dumps({"out": str(a.out), "card": str(a.card),
                      "candidates": card["candidates"], "kept": card["kept"],
                      "verdict": card["verdict"]}, indent=2, sort_keys=True))
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
