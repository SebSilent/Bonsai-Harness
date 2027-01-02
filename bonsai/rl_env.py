"""Plain Python RL environment wrapper for Bonsai desk episodes.

The environment is deliberately dependency-free and bench-agnostic. Callers
inject a reward function, so production code does not import benchmark
generators or answer keys. The default step path executes a model reply through
the existing directive pipeline and returns a verifiable reward tuple.
"""

from __future__ import annotations

from typing import Callable

from . import desk_runtime, mind_store


RewardFn = Callable[[str, object, str, dict], dict]


class RLEnv:
    """Episode interface around the committed harness turn pipeline.

    `reset(seed, task)` prepares a fresh logical episode.
    `step(action)` executes one assistant reply and returns:
    ``(observation, reward, done, info)``.

    The reward function receives ``(mind_id, task, reply, pipeline_result)``
    and must return a dict containing at least ``reward``. It may also return
    ``success``, ``accepted``, ``violations``, and ``done``.
    """

    def __init__(self, mind_id: str, task_id: str, *, reward_fn: RewardFn,
                 window: int = 16384, max_steps: int = 1) -> None:
        self.mind_id = mind_id
        self.task_id = task_id
        self.reward_fn = reward_fn
        self.window = int(window)
        self.max_steps = max(1, int(max_steps))
        self.seed = None
        self.task = None
        self.steps = 0
        self.done = True
        self.trajectory: list[dict] = []

    def reset(self, seed: int, task: object) -> dict:
        self.seed = int(seed)
        self.task = task
        self.steps = 0
        self.done = False
        self.trajectory = []
        return {
            "observation": task,
            "seed": self.seed,
            "task_id": self.task_id,
            "window": self.window,
            "max_steps": self.max_steps,
        }

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("episode is done; call reset() first")
        self.steps += 1
        state_revision = mind_store.revision(self.mind_id)
        try:
            result = desk_runtime.process_reply(
                self.mind_id, str(action or ""), task_id=self.task_id,
                state_revision=state_revision)
            error = None
        except Exception as exc:  # noqa: BLE001 - env keeps episode inspectable
            result = {"error": f"{type(exc).__name__}: {exc}"}
            error = result["error"]

        parse = result.get("parse") or {}
        violations = list(parse.get("violations") or [])
        directive_rows = result.get("directives") or []
        delta = result.get("delta") or {}
        accepted_delta = bool(delta.get("ok"))
        rejected_delta = (delta.get("verdict") == "rejected" and
                          delta.get("ok") is False)
        accepted_directives = sum(1 for d in directive_rows if d.get("ok") and
                                  not d.get("denied"))
        rejected_directives = sum(1 for d in directive_rows if not d.get("ok") and
                                  d.get("verdict") == "rejected")

        reward_data = self.reward_fn(self.mind_id, self.task, str(action or ""), result)
        if not isinstance(reward_data, dict):
            reward_data = {"reward": float(reward_data or 0)}
        reward = float(reward_data.get("reward") or 0.0)
        done = bool(reward_data.get("done", self.steps >= self.max_steps))
        rejection_free = bool(
            reward_data.get("rejection_free",
                            not violations and not rejected_delta and
                            rejected_directives == 0))
        info = {
            "seed": self.seed,
            "step": self.steps,
            "state_revision": state_revision,
            "violations": [v.get("code") for v in violations],
            "accepted_delta": accepted_delta,
            "rejected_delta": rejected_delta,
            "accepted_directives": accepted_directives,
            "rejected_directives": rejected_directives,
            "rejection_free": rejection_free,
            "success": bool(reward_data.get("success", reward >= 1.0)),
            "reward_data": reward_data,
            "pipeline_result": result,
            "error": error,
        }
        self.done = done
        self.trajectory.append({"action": action, "reward": reward,
                                "done": done, "info": info})
        observation = {
            "verdicts": result.get("directives", []),
            "delta": delta,
            "stale_repair": result.get("stale_repair"),
            "key_repair": result.get("key_repair"),
        }
        return observation, reward, done, info

    def run_turn(self, stream_chat: Callable, *, tools=None,
                 temperature=None, max_tokens=None) -> dict:
        """Run one harness turn and feed its final reply into step().

        `stream_chat` is the engine transport callable. This keeps the episode
        interface compatible with the existing turn loop without importing a
        benchmark or a network client here.
        """
        chunks = []
        usage = {}
        for ev in stream_chat(
                [{"role": "user", "content": self.task}],
                tools=tools, temperature=temperature, max_tokens=max_tokens):
            if ev.get("type") == "text":
                chunks.append(ev.get("delta") or "")
            elif ev.get("type") == "usage":
                usage = ev.get("usage") or {}
        reply = "".join(chunks).strip()
        observation, reward, done, info = self.step(reply)
        info["usage"] = usage
        return {"observation": observation, "reward": reward,
                "done": done, "info": info, "reply": reply}
