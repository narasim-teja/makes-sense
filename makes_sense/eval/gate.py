"""Give a backend's fix predictions the keyboard's word-list gate, so a model is judged with the list it would ship with.

    python -m makes_sense.eval.gate --items eval_sets --preds preds --backend grpo2 --words words.txt --size 15000

A typed word on the list is left as typed, and a fix stands only when the word it puts in is on the list; anything
else falls back to the typed word. Writes `<backend>.gated-fix-<set>-seed<k>.jsonl` beside the backend's files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from makes_sense.eval.items import read_items
from makes_sense.eval.score import read_preds
from makes_sense.tasks import last_word


def gate(typed: str, fixed: str | None, words: set[str]) -> str:
    """What the keyboard keeps of a model's fix: `fixed` only when `typed` is unlisted and `fixed` is listed."""
    if fixed is None or typed.lower() in words or fixed.lower() not in words:
        return typed
    return fixed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True, help="folder of <set>-seed<k>.jsonl")
    parser.add_argument("--preds", type=Path, required=True, help="folder of <backend>-<set>-seed<k>.jsonl")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--words", type=Path, required=True, help="words, most frequent first")
    parser.add_argument("--size", type=int, required=True, help="the keyboard keeps this many of --words")
    args = parser.parse_args(argv)
    words = set(args.words.read_text().split()[: args.size])
    written = 0
    for path in sorted(args.preds.glob(f"{args.backend}-fix-*-seed*.jsonl")):
        items = read_items(args.items / path.name.removeprefix(f"{args.backend}-"))
        preds = read_preds(path)
        with (args.preds / f"{args.backend}.gated-{path.name.removeprefix(args.backend + '-')}").open("w") as out:
            for item in items:
                kept = gate(last_word(item.context), preds[item.id], words)
                out.write(json.dumps({"id": item.id, "task": item.task, "reply": kept, "output": kept}) + "\n")
        written += 1
    sys.stdout.write(f"{written} fix sets gated for {args.backend} ({len(words)} words)\n")


if __name__ == "__main__":
    main()
