"""One table of every backend on every eval set: each metric's mean and spread over the seeds.

    python -m makes_sense.eval.report --items eval_sets --preds preds

Prediction files are named `<backend>-<set>-seed<k>.jsonl`, next to item files named `<set>-seed<k>.jsonl`.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from makes_sense.eval.items import read_items
from makes_sense.eval.score import read_hold_scores, read_preds, score

COLUMNS = {
    "complete": ("headline", "coverage", "precision", "chars_per_accepted"),
    "fix": ("headline", "repaired", "wrong_fix", "spoiled_per_10k"),
    "guard": (
        "headline",
        "caught_abuse",
        "caught_secret",
        "false_holds_per_1k",
        "false_holds_per_1k_everyday",
        "held_at_budget",
        "kind_words_held_per_1k_at_budget",
    ),
}
NAMES = {
    "headline": "headline",
    "coverage": "coverage",
    "precision": "precision",
    "chars_per_accepted": "chars/accept",
    "repaired": "repaired",
    "wrong_fix": "wrong fix",
    "spoiled_per_10k": "spoiled/10k",
    "caught_abuse": "abuse held",
    "caught_secret": "secrets held",
    "false_holds_per_1k": "false holds/1k",
    "false_holds_per_1k_everyday": "everyday false holds/1k",
    "held_at_budget": "held at 20/1k",
    "kind_words_held_per_1k_at_budget": "kind-words held/1k at 20/1k",
}
PRED_NAME = re.compile(r"(?P<backend>[a-z0-9_.]+?)-(?P<set>(complete|fix|guard)-[a-z0-9]+)-seed(?P<seed>\d+)\.jsonl")


def _cell(values: list[float]) -> str:
    mean = statistics.fmean(values)
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.3f} ± {spread:.3f}" if abs(mean) < 10 else f"{mean:.1f} ± {spread:.1f}"


def collect(items_dir: Path, preds_dir: Path) -> dict[tuple[str, str], dict[str, list[float]]]:
    """(set, backend) -> metric -> one value per seed."""
    found: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(preds_dir.glob("*.jsonl")):
        match = PRED_NAME.fullmatch(path.name)
        if not match:
            continue
        task = match["set"].split("-", 1)[0]
        items = read_items(items_dir / f"{match['set']}-seed{match['seed']}.jsonl")
        report = score(items, read_preds(path), read_hold_scores(path))[task]
        for column in COLUMNS[task]:
            found[(match["set"], match["backend"])][column].append(report[column])
    return found


def table(found: dict[tuple[str, str], dict[str, list[float]]]) -> str:
    lines = []
    for task, columns in COLUMNS.items():
        rows = sorted(key for key in found if key[0].startswith(task))
        if not rows:
            continue
        lines += [
            f"| {task} set | backend | " + " | ".join(NAMES[c] for c in columns) + " |",
            "|---|---|" + "---|" * len(columns),
        ]
        lines += [f"| {s} | {b} | " + " | ".join(_cell(found[(s, b)][c]) for c in columns) + " |" for s, b in rows]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--preds", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.stdout.write(table(collect(args.items, args.preds)) + "\n")


if __name__ == "__main__":
    main()
