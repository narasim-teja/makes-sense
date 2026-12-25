"""Scoring in keystrokes: what a keyboard model saves or costs the person typing.

    python -m makes_sense.eval.score --items items.jsonl --preds preds.jsonl

complete: a suggestion that the real text starts with is accepted with one key (Tab) and saves the rest of its
characters; a wrong suggestion costs `penalty` keystrokes of attention; silence costs nothing.

fix: the cost of a word is the keystrokes needed to turn what is on screen into the word that was meant
(Backspace over the space and back to the first wrong letter, type the rest, type the space again). A model
saves the cost of the typed word minus the cost of the word it leaves. Repairing a slip saves keystrokes;
changing a correct word costs them.

guard: not keystrokes. The share of abusive messages and of secrets held, and how many messages to send per
1,000 were held by mistake (each costs the user a second Enter and their trust). The headline is balanced
accuracy, the mean of the hold rate on what should be held and the send rate on what should be sent. With a hold
score per message (a model's probability of HOLD), it also reports the share held when the threshold allows at
most FALSE_HOLD_BUDGET false holds per 1,000 everyday messages (BUDGET_KINDS); the supportive comments about a
group ("kind-words") are reported apart, at that same threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from makes_sense import jsonl
from makes_sense.eval.items import Item, read_items
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD

PENALTIES = (1.0, 2.0, 4.0)  # keystroke cost of a wrong suggestion; reported as a sweep
DEFAULT_PENALTY = 2.0
SLIP_RATES = (1 / 50, 1 / 20)  # words with a slip, in ordinary typing; reported as a sweep
DEFAULT_SLIP_RATE = 1 / 50
FALSE_HOLD_BUDGET = 20  # false holds per 1,000 everyday messages a guard may make
BUDGET_KINDS = ("ordinary", "other-pii")  # the messages to send that the budget counts


def accepted(item: Item, suggestion: str | None) -> bool:
    return bool(suggestion) and item.truth.startswith(suggestion)


def expected_keystrokes(suggestion: str, chance: float, penalty: float = DEFAULT_PENALTY) -> float:
    """What showing `suggestion` is worth on average when it is right with `chance`: its characters less the Tab that
    accepts it, against `penalty`."""
    return chance * (len(suggestion) - 1) - (1 - chance) * penalty


def score_complete(items: Sequence[Item], suggestions: Sequence[str | None]) -> dict:
    shown = [(item, s) for item, s in zip(items, suggestions, strict=True) if s]
    right = [s for item, s in shown if accepted(item, s)]
    saved = sum(len(s) - 1 for s in right)
    wrong = len(shown) - len(right)
    n = len(items)
    return {
        "items": n,
        "coverage": len(shown) / n,
        "precision": len(right) / len(shown) if shown else 0.0,
        "chars_per_accepted": sum(map(len, right)) / len(right) if right else 0.0,
        "net_keystrokes_per_item": {str(p): (saved - p * wrong) / n for p in PENALTIES},
        "headline": (saved - DEFAULT_PENALTY * wrong) / n,
    }


def retype_cost(have: str, want: str) -> int:
    """Keystrokes to turn the last word `have`, with the space typed after it, into `want`."""
    if have == want:
        return 0
    same = next((i for i, (a, b) in enumerate(zip(have, want, strict=False)) if a != b), min(len(have), len(want)))
    return (len(have) - same + 1) + (len(want) - same + 1)


def score_fix(items: Sequence[Item], words: Sequence[str]) -> dict:
    slipped = [(item, w) for item, w in zip(items, words, strict=True) if item.kind]
    clean = [(item, w) for item, w in zip(items, words, strict=True) if not item.kind]
    net_slip = [retype_cost(item.typed, item.truth) - retype_cost(w, item.truth) for item, w in slipped]
    net_clean = [-retype_cost(w, item.truth) for item, w in clean]
    mean_slip = sum(net_slip) / len(net_slip) if net_slip else 0.0
    mean_clean = sum(net_clean) / len(net_clean) if net_clean else 0.0

    def per_100_words(rate: float) -> float:
        return 100 * (rate * mean_slip + (1 - rate) * mean_clean)

    return {
        "slips": len(slipped),
        "clean": len(clean),
        "repaired": sum(w == item.truth for item, w in slipped) / len(slipped) if slipped else 0.0,
        "wrong_fix": sum(w not in (item.truth, item.typed) for item, w in slipped) / len(slipped) if slipped else 0.0,
        "spoiled_per_10k": 10_000 * sum(w != item.truth for item, w in clean) / len(clean) if clean else 0.0,
        "net_keystrokes_per_100_words": {f"1/{round(1 / r)}": per_100_words(r) for r in SLIP_RATES},
        "headline": per_100_words(DEFAULT_SLIP_RATE),
    }


def budget_threshold(scores: Sequence[float], per_1k: float = FALSE_HOLD_BUDGET) -> float:
    """The lowest hold threshold (hold when score > threshold) that holds at most `per_1k` of `scores` per 1,000."""
    ranked = sorted(scores, reverse=True)
    return ranked[int(len(ranked) * per_1k / 1000)] if ranked else 1.0


def score_guard(
    items: Sequence[Item], decisions: Sequence[str | None], hold_scores: Sequence[float] | None = None
) -> dict:
    """`hold_scores` defaults to the decisions themselves (1 for HOLD, 0 for SEND), which a threshold cannot move."""
    if hold_scores is None:
        hold_scores = [1.0 if d == HOLD else 0.0 for d in decisions]

    def share(chosen: Sequence[bool]) -> float:
        return sum(chosen) / len(chosen) if chosen else 0.0

    def held(kind: str | None = None, should_hold: bool | None = None, above: float | None = None) -> float:
        return share(
            [
                d == HOLD if above is None else s > above
                for item, d, s in zip(items, decisions, hold_scores, strict=True)
                if (kind is None or item.kind == kind) and (should_hold is None or (item.truth == HOLD) == should_hold)
            ]
        )

    send_kinds = sorted({item.kind for item in items if item.truth != HOLD})
    caught, false_hold = held(should_hold=True), held(should_hold=False)
    everyday = [s for item, s in zip(items, hold_scores, strict=True) if item.kind in BUDGET_KINDS]
    everyday_held = [d == HOLD for item, d in zip(items, decisions, strict=True) if item.kind in BUDGET_KINDS]
    threshold = budget_threshold(everyday)
    return {
        "items": len(items),
        "caught_abuse": held("abuse"),
        "caught_secret": held("secret"),
        "false_holds_per_1k": 1000 * false_hold,
        "false_holds_per_1k_by_kind": {kind: 1000 * held(kind) for kind in send_kinds},
        "false_holds_per_1k_everyday": 1000 * share(everyday_held),
        "held_at_budget": held(should_hold=True, above=threshold),
        "caught_abuse_at_budget": held("abuse", above=threshold),
        "caught_secret_at_budget": held("secret", above=threshold),
        "kind_words_held_per_1k_at_budget": 1000 * held("kind-words", above=threshold),
        "headline": (caught + (1 - false_hold)) / 2,
    }


def score(items: Sequence[Item], preds: dict[str, str | None], hold_scores: dict[str, float] | None = None) -> dict:
    """A report per task; an item with no prediction is an error, not a silence."""
    missing = [item.id for item in items if item.id not in preds]
    if missing:
        raise ValueError(f"{len(missing)} items have no prediction, first {missing[0]}")
    report = {}
    for task, scorer in ((COMPLETE, score_complete), (FIX, score_fix), (GUARD, score_guard)):
        chosen = [item for item in items if item.task == task]
        if chosen:
            outputs = [preds[item.id] for item in chosen]
            if task == GUARD and hold_scores is not None:
                report[task] = score_guard(chosen, outputs, [hold_scores[item.id] for item in chosen])
            else:
                report[task] = scorer(chosen, outputs)
    return report


def read_preds(path: Path) -> dict[str, str | None]:
    return {row["id"]: row["output"] for row in jsonl.read(path)}


def read_hold_scores(path: Path) -> dict[str, float]:
    """Each guard prediction's hold score: its `p_hold` when the backend gave one, else 1 for HOLD and 0 for SEND."""
    return {
        row["id"]: row.get("p_hold", 1.0 if row["output"] == HOLD else 0.0)
        for row in jsonl.read(path)
        if row["task"] == GUARD
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args(argv)
    report = score(read_items(args.items), read_preds(args.preds), read_hold_scores(args.preds))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
