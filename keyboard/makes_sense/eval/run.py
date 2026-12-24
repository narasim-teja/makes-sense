"""Score a model on the whole benchmark in one command, inside Halo's training image, on one GPU.

    python -m makes_sense.eval.run --model google/gemma-4-E2B-it --name base --out /tmp/makes-sense-eval
    python -m makes_sense.eval.run --model <tuned checkpoint> --name tuned --out /tmp/makes-sense-eval

Reads the eval sets shipped in makes_sense/eval_sets (seeds 1 to 3), or `--items` for fresh ones made by
`python -m makes_sense.eval.build --out <dir> --seeds 4 5 6`. Writes `<name>-<set>-seed<k>.jsonl` into `--out`
and prints the table of every model scored there so far, each metric as its mean and spread over the seeds.
Decoding is greedy, so a seed names an item set. The base model loads at its pinned revision.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from makes_sense.base_model import BASE_MODEL, BASE_REVISION
from makes_sense.eval.items import read_items
from makes_sense.eval.local_model import BATCH, LocalModel
from makes_sense.eval.predict import write_predictions
from makes_sense.eval.report import collect, table

EVAL_SETS = Path(__file__).resolve().parent.parent / "eval_sets"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, help="a Hub ID or a local checkpoint folder")
    parser.add_argument("--name", required=True, help="the model's name in the table: lower case, digits, _ and .")
    parser.add_argument("--items", type=Path, default=EVAL_SETS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH)
    args = parser.parse_args(argv)
    files = sorted(args.items.glob("*-seed*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no <set>-seed<k>.jsonl files in {args.items}")
    args.out.mkdir(parents=True, exist_ok=True)
    model = LocalModel(args.model, BASE_REVISION if args.model == BASE_MODEL else None)
    for path in files:
        items = read_items(path)
        answered = model.answer(items, args.batch_size)
        replies, scores = [reply for reply, _ in answered], [p_hold for _, p_hold in answered]
        write_predictions(items, replies, scores, args.out / f"{args.name}-{path.name}")
        sys.stdout.write(f"{len(items)} items of {path.name} scored\n")
        sys.stdout.flush()
    sys.stdout.write(table(collect(args.items, args.out)) + "\n")


if __name__ == "__main__":
    main()
