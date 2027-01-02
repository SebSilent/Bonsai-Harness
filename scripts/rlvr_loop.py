#!/usr/bin/env python3
"""RLVR rollout-only loop with group-relative advantage labels.

No gradient update is performed. The script runs live rollouts, groups them by
task family, and emits advantage labels using reward minus group mean. If the
engine is unavailable, it records the failure and does not synthesize data.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.rl_harvest import FAMILIES, run_rollout  # noqa: E402
from bonsai import c1  # noqa: E402

DEFAULT_SEED = 20270112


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
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--engine-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--lane", choices=["c1", "base"], default="c1")
    ap.add_argument("--home", default=str(ROOT / "eval-artifacts" / "rlvr_home"))
    ap.add_argument("--window", type=int, default=16384)
    ap.add_argument("--group-size", type=int, default=3)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "rlvr_rollout.json")
    ap.add_argument("--summary", type=Path,
                    default=ROOT / "docs" / "artifacts" / "rlvr-rollout.json")
    a = ap.parse_args()
    Path(a.home).mkdir(parents=True, exist_ok=True)
    fingerprint = c1.served_fingerprint(a.engine_url, expect_adapter=(a.lane == "c1"),
                                        grammar_mode="plain", lane=a.lane)
    run_id = str(int(time.time()))
    rows = []
    for family in FAMILIES:
        for index in range(a.group_size):
            row = run_rollout(family, a.seed, index, engine_url=a.engine_url,
                              home=a.home, run_id=run_id, window=a.window,
                              fingerprint=fingerprint)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in (
                "family", "index", "status", "success", "reward",
                "prompt_tokens_actual")}, sort_keys=True), flush=True)
    groups = {}
    for family in FAMILIES:
        fam_rows = [r for r in rows if r["family"] == family]
        rewards = [float(r.get("reward") or 0) for r in fam_rows]
        mean = statistics.fmean(rewards) if rewards else 0.0
        std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
        for r in fam_rows:
            r["advantage"] = round(float(r.get("reward") or 0) - mean, 4)
        groups[family] = {
            "group_size": len(fam_rows),
            "reward_mean": round(mean, 4),
            "reward_std": round(std, 4),
            "success": sum(1 for r in fam_rows if r.get("success")),
            "kept": sum(1 for r in fam_rows if r.get("kept")),
        }
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "lane": a.lane,
        "model_fingerprint": fingerprint,
        "mode": "rollout-only",
        "training_run": False,
        "training_hardware": "insufficient for bf16 LoRA on 27B model",
        "groups": groups,
        "rows": rows,
        "verdict": "kept" if any(r.get("status") == "ok" for r in rows) else "killed",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.summary.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    summary = {k: payload[k] for k in ("generated", "seed", "git_commit", "lane",
                                       "model_fingerprint", "mode",
                                       "training_run", "training_hardware",
                                       "groups", "verdict")}
    a.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if payload["verdict"] == "kept" else 1


if __name__ == "__main__":
    raise SystemExit(main())
