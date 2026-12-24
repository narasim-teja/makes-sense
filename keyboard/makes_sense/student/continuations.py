"""A teacher's completions as extra plain text for the student: each context with the continuation it offered.

    python -m makes_sense.student.continuations --inputs student/complete-inputs.jsonl \
        --preds student/complete-inputs-preds-grpo2.jsonl --out student/continuations-grpo2.jsonl
    python -m makes_sense.student.continuations --inputs student/complete-inputs.jsonl \
        --preds student/complete-inputs-preds-grpo2.jsonl --truth --out student/continuations-truth.jsonl

Only an offer makes a row. --truth keeps the contexts the teacher answered but writes the real text, cut to the
offer's length: the control arm, with the same contexts and characters and no teacher. --chars caps the symbols the
student will read (each row's window), taking rows in a seeded order, so arms compare at equal text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

from makes_sense.eval.items import read_items
from makes_sense.eval.score import read_preds
from makes_sense.student.rows import MAX_ANSWER, clean, continuation_row


def continuations(items, offers: dict[str, str | None], truth: bool) -> list[str]:
    """Context plus continuation for every item the teacher made an offer on."""
    texts = []
    for item in items:
        offer = clean(offers.get(item.id) or "")[:MAX_ANSWER]
        if offer.strip():
            texts.append(item.context + (item.truth[: len(offer)] if truth else offer))
    return texts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--inputs", type=Path, required=True, help="completion items the teacher answered")
    parser.add_argument("--preds", type=Path, required=True, help="the teacher's answers on --inputs")
    parser.add_argument("--truth", action="store_true", help="write the real text instead of the offer")
    parser.add_argument("--chars", type=int, help="stop before the rows' windows pass this many characters")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = continuations(read_items(args.inputs), read_preds(args.preds), args.truth)
    Random(args.seed).shuffle(texts)
    written = 0
    with args.out.open("w") as f:
        for text in texts:
            size = len(continuation_row(text))
            if args.chars is not None and written + size > args.chars:
                break
            f.write(json.dumps({"continuation": text}) + "\n")
            written += size
    sys.stdout.write(json.dumps({"offers": len(texts), "characters": written, "out": str(args.out)}) + "\n")


if __name__ == "__main__":
    main()
