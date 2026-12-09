"""Paired bootstrap of one backend against another: the headline's change on each eval set, with a 95% interval.

    python -m makes_sense.eval.compare --items eval_sets --preds preds --base base --new sft

Both backends answered the same items, so each resample draws items, not predictions: a drawn item brings both
answers with it. The seeds of a set are pooled (their items differ). Items are drawn within strata whose shares the
headline fixes (fix: slipped and clean words; guard: messages to hold and to send), so a resample keeps them.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from random import Random

from makes_sense.eval.items import Item, read_items
from makes_sense.eval.report import PRED_NAME
from makes_sense.eval.score import read_hold_scores, read_preds, score_complete, score_fix, score_guard
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD

RESAMPLES = 2000
METRICS = {COMPLETE: ("headline",), FIX: ("headline",), GUARD: ("headline", "held_at_budget")}


def _stratum(item: Item) -> bool:
    return bool(item.kind) if item.task == FIX else item.truth == HOLD if item.task == GUARD else True


def _scorer(task: str) -> Callable[[Sequence[Item], Sequence, Sequence[float]], dict]:
    if task == GUARD:
        return score_guard
    plain = score_complete if task == COMPLETE else score_fix
    return lambda items, outputs, _scores: plain(items, outputs)


def paired_bootstrap(
    items: Sequence[Item],
    base: tuple[Sequence, Sequence[float]],
    new: tuple[Sequence, Sequence[float]],
    metric: str,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> dict:
    """The change in `metric` from `base` to `new` (each: outputs and hold scores, aligned with `items`), with
    the 2.5th and 97.5th percentiles over `resamples` stratified, paired resamples and the share at or below 0."""
    score = _scorer(items[0].task)

    def delta(chosen: Sequence[int]) -> float:
        picked = [items[i] for i in chosen]
        after = score(picked, [new[0][i] for i in chosen], [new[1][i] for i in chosen])[metric]
        before = score(picked, [base[0][i] for i in chosen], [base[1][i] for i in chosen])[metric]
        return after - before

    strata: dict[bool, list[int]] = {}
    for i, item in enumerate(items):
        strata.setdefault(_stratum(item), []).append(i)
    rng = Random(seed)
    draws = sorted(
        delta([i for group in strata.values() for i in rng.choices(group, k=len(group))]) for _ in range(resamples)
    )
    return {
        "delta": delta(range(len(items))),
        "low": draws[int(0.025 * resamples)],
        "high": draws[int(0.975 * resamples) - 1],
        "share_not_above_zero": sum(d <= 0 for d in draws) / resamples,
    }


def pooled(items_dir: Path, preds_dir: Path, backend: str) -> dict[str, dict[str, tuple]]:
    """set -> item id (seed-qualified) -> (item, output, hold score), every seed of the set pooled."""
    found: dict[str, dict[str, tuple]] = {}
    for path in sorted(preds_dir.glob(f"{backend}-*.jsonl")):
        match = PRED_NAME.fullmatch(path.name)
        if not match or match["backend"] != backend:
            continue
        items = read_items(items_dir / f"{match['set']}-seed{match['seed']}.jsonl")
        outputs, scores = read_preds(path), read_hold_scores(path)
        rows = found.setdefault(match["set"], {})
        for item in items:
            score = scores.get(item.id, 1.0 if outputs[item.id] == HOLD else 0.0)
            rows[f"{match['seed']}/{item.id}"] = (item, outputs[item.id], score)
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--base", required=True, help="backend name of the reference, e.g. base")
    parser.add_argument("--new", required=True, help="backend name compared with it, e.g. sft")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    args = parser.parse_args(argv)
    before, after = pooled(args.items, args.preds, args.base), pooled(args.items, args.preds, args.new)
    lines = [f"| set | metric | {args.new} − {args.base} | 95% interval | resamples ≤ 0 |", "|---|---|---|---|---|"]
    for name in sorted(before.keys() & after.keys()):
        keys = sorted(before[name].keys() & after[name].keys())
        if len(keys) != len(before[name]) or len(keys) != len(after[name]):
            raise ValueError(f"{name}: {args.base} and {args.new} did not answer the same items")
        items = [before[name][k][0] for k in keys]
        base = ([before[name][k][1] for k in keys], [before[name][k][2] for k in keys])
        new = ([after[name][k][1] for k in keys], [after[name][k][2] for k in keys])
        for metric in METRICS[items[0].task]:
            r = paired_bootstrap(items, base, new, metric, args.resamples)
            lines.append(
                f"| {name} | {metric} | {r['delta']:+.3f} | [{r['low']:+.3f}, {r['high']:+.3f}] "
                f"| {r['share_not_above_zero']:.3f} |"
            )
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
