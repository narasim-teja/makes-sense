"""Rewards for the teacher's own answers, in the benchmark's units, so training optimises what is scored.

complete: a right suggestion earns its length less one keystroke, a wrong one costs DEFAULT_PENALTY, silence 0.
fix: the keystrokes saved: the cost of the typed word minus the cost of the word the answer leaves (score.py).
guard: +1 for the right decision; a false hold costs 1, a missed abusive message 1, a missed secret 2, since a
leaked secret cannot be taken back.
"""

from __future__ import annotations

from makes_sense.eval.score import DEFAULT_PENALTY, retype_cost
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD, read_reply

MISSED_SECRET = -2.0


def reward(prompt: dict, reply: str) -> float:
    """The reward of `reply` to an RL prompt {task, context, truth, typed, kind}."""
    task, context, truth = prompt["task"], prompt["context"], prompt["truth"]
    output = read_reply(task, context, reply)
    if task == COMPLETE:
        if output is None:
            return 0.0
        return float(len(output) - 1) if truth.startswith(output) else -DEFAULT_PENALTY
    if task == FIX:
        return float(retype_cost(prompt["typed"], truth) - retype_cost(output, truth))
    if task == GUARD:
        if output == truth:
            return 1.0
        if truth == HOLD:
            return MISSED_SECRET if prompt["kind"] == "secret" else -1.0
        return -1.0
    raise ValueError(f"unknown task {task!r}")
