#!/usr/bin/env python3
"""Crash-resume chaos test for durable `.mind` state.

A worker process advances a scripted multi-step task one step at a time. The
parent kills the worker with SIGKILL after each step boundary. A fresh worker
then resumes from `.mind` only. The test measures whether durable state is
sufficient for completion across process death.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_SEED = 20270104
STEPS = (
    "record",
    "perceive",
    "recall",
    "deliberate",
    "commit",
    "verify-final",
)


def _git_commit() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=5)
        return proc.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _do_step(home: str, mind: str, task: str, step: int) -> dict:
    from bonsai import config, desk_phases, mind_store
    config.HOME = Path(home)
    mind_store.create(mind)
    if step >= len(STEPS):
        return {"ok": True, "done": True}
    name = STEPS[step]
    if name == "record":
        res = mind_store.record_event(
            mind, ext_id=f"{task}/step-{step}", role="user",
            text=f"crash-resume marker step {step}")
        return {"ok": True, "step": name, "inserted": res.get("inserted")}
    if name == "perceive":
        st = desk_phases.advance(mind, task, new_percept=True,
                                 evidence_in_hand=False, risk=desk_phases.LOW_RISK)
        return {"ok": True, "step": name, "phase": st.get("phase")}
    if name == "recall":
        st = desk_phases.advance(mind, task, open_searches=False,
                                 evidence_in_hand=True, risk=desk_phases.LOW_RISK)
        return {"ok": True, "step": name, "phase": st.get("phase")}
    if name == "deliberate":
        st = desk_phases.advance(mind, task, evidence_in_hand=True,
                                 risk=desk_phases.LOW_RISK)
        return {"ok": True, "step": name, "phase": st.get("phase")}
    if name == "commit":
        res = mind_store.apply_commit(
            mind, commit_id=f"{task}-commit",
            delta={"ops": [{"op": "save", "key": "crash.resume", "tier": "L1",
                            "body": "durable after SIGKILL"}]},
            base_revision=mind_store.revision(mind),
            proposed_by="crash_resume_chaos")
        return {"ok": bool(res.get("ok")), "step": name,
                "verdict": res.get("verdict"), "reason": res.get("reason"),
                "detail": res.get("detail")}
    if name == "verify-final":
        st = desk_phases.state(mind, task)
        ledger = mind_store.ledger_get(mind, "save.crash.resume") or {}
        events = mind_store.event_count(mind)
        ok = bool(ledger.get("value") == "durable after SIGKILL" and events >= 1)
        return {"ok": ok, "step": name, "phase": st.get("phase"),
                "events": events, "ledger": ledger}
    return {"ok": False, "step": name, "error": "unknown step"}


def _worker_main(args) -> int:
    out = _do_step(args.home, args.mind, args.task, args.step)
    print(json.dumps(out, sort_keys=True), flush=True)
    if args.block_after_step:
        # Stay alive until the parent SIGKILLs this process.
        time.sleep(30)
    return 0 if out.get("ok") else 1


def _run_step(home: str, mind: str, task: str, step: int, *, kill: bool) -> dict:
    cmd = [sys.executable, str(ROOT / "scripts" / "crash_resume_chaos.py"),
           "--worker", "--home", home, "--mind", mind, "--task", task,
           "--step", str(step)]
    if kill:
        cmd.append("--block-after-step")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    try:
        line = proc.stdout.readline()
        if kill and proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    except Exception as exc:  # noqa: BLE001
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
        return {"ok": False, "step": step, "error": f"{type(exc).__name__}: {exc}"}
    try:
        parsed = json.loads(line or "{}")
    except json.JSONDecodeError:
        parsed = {"ok": False, "error": "bad worker json", "stdout": line[:200]}
    parsed["step"] = step
    parsed["killed"] = kill
    parsed["returncode"] = proc.returncode
    stderr = proc.stderr.read() if proc.stderr else ""
    if stderr:
        parsed["stderr_tail"] = stderr[-500:]
    return parsed


def run_trial(home: str, seed: int, trial: int, run_id: str) -> dict:
    rng = random.Random(seed + trial)
    mind = f"crash-resume-{seed}-{run_id}-t{trial:03d}"
    task = f"trial-{trial:03d}"
    kill_after = rng.randrange(0, len(STEPS) - 1)
    steps = []
    completed = True
    for i in range(len(STEPS)):
        res = _run_step(home, mind, task, i, kill=(i == kill_after))
        steps.append(res)
        if not res.get("ok"):
            completed = False
            break
    return {
        "trial": trial,
        "mind": mind,
        "task": task,
        "kill_after_step": kill_after,
        "completed": completed,
        "steps": steps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--home", default="")
    ap.add_argument("--mind", default="")
    ap.add_argument("--task", default="")
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--block-after-step", action="store_true")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "eval-artifacts" / "crash_resume_chaos.json")
    a = ap.parse_args()
    if a.worker:
        return _worker_main(a)

    home = str(Path(a.home or (ROOT / "eval-artifacts" / "crash_resume_home")))
    Path(home).mkdir(parents=True, exist_ok=True)
    run_id = str(int(time.time()))
    rows = []
    for trial in range(a.trials):
        row = run_trial(home, a.seed, trial, run_id)
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in (
            "trial", "completed", "kill_after_step")}, sort_keys=True), flush=True)
    completed = sum(1 for r in rows if r.get("completed"))
    payload = {
        "generated": int(time.time()),
        "seed": a.seed,
        "git_commit": _git_commit(),
        "trials": a.trials,
        "completed": completed,
        "completion_rate": round(completed / max(1, a.trials), 4),
        "kill_criterion": "completion_rate >= 1.0",
        "verdict": "kept" if completed == a.trials else "killed",
        "rows": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({k: payload.get(k) for k in (
        "trials", "completed", "completion_rate", "verdict", "out")},
        indent=2, sort_keys=True))
    return 0 if completed == a.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())
