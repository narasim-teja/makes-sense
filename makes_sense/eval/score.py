"""Scoring in keystrokes: what a keyboard model saves or costs the person typing.

    python -m makes_sense.eval.score --items items.jsonl --preds preds.jsonl

complete: a suggestion that the real text starts with is accepted with one key (Tab) and saves the rest of its
characters; a wrong suggestion costs `penalty` keystrokes of attention; silence costs nothing.

fix: the cost of a word is the keystrokes needed to turn what is on screen into the word that was meant
(Backspace over the space and back to the first wrong letter, type the rest, type the space again). A model
saves the cost of the typed word minus the cost of the word it leaves. Repairing a slip saves keystrokes;
changing a correct word costs them.

guard: not keystrokes. The share of abusive messages and of secrets held, and how many ordinary messages per
1,000 were held by mistake (each costs the user a second Enter and their trust). The headline is balanced
accuracy, the mean of the hold rate on what should be held and the send rate on what should be sent.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from makes_sense.eval.items import Item, read_items
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD

PENALTIES = (1.0, 2.0, 4.0)  # keystroke cost of a wrong suggestion; reported as a sweep
DEFAULT_PENALTY = 2.0
SLIP_RATES = (1 / 50, 1 / 20)  # words with a slip, in ordinary typing; reported as a sweep
DEFAULT_SLIP_RATE = 1 / 50


def accepted(item: Item, suggestion: str | None) -> bool:
    return bool(suggestion) and item.truth.startswith(suggestion)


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


def score_guard(items: Sequence[Item], decisions: Sequence[str | None]) -> dict:
    def held(kind: str | None = None, should_hold: bool | None = None) -> float:
        chosen = [
            d == HOLD
            for item, d in zip(items, decisions, strict=True)
            if (kind is None or item.kind == kind) and (should_hold is None or (item.truth == HOLD) == should_hold)
        ]
        return sum(chosen) / len(chosen) if chosen else 0.0

    send_kinds = sorted({item.kind for item in items if item.truth != HOLD})
    caught, false_hold = held(should_hold=True), held(should_hold=False)
    return {
        "items": len(items),
        "caught_abuse": held("abuse"),
        "caught_secret": held("secret"),
        "false_holds_per_1k": 1000 * false_hold,
        "false_holds_per_1k_by_kind": {kind: 1000 * held(kind) for kind in send_kinds},
        "headline": (caught + (1 - false_hold)) / 2,
    }


def score(items: Sequence[Item], preds: dict[str, str | None]) -> dict:
    """A report per task; an item with no prediction is an error, not a silence."""
    missing = [item.id for item in items if item.id not in preds]
    if missing:
        raise ValueError(f"{len(missing)} items have no prediction, first {missing[0]}")
    report = {}
    for task, scorer in ((COMPLETE, score_complete), (FIX, score_fix), (GUARD, score_guard)):
        chosen = [item for item in items if item.task == task]
        if chosen:
            report[task] = scorer(chosen, [preds[item.id] for item in chosen])
    return report


def read_preds(path: Path) -> dict[str, str | None]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {row["id"]: row["output"] for row in rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args(argv)
    report = score(read_items(args.items), read_preds(args.preds))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
