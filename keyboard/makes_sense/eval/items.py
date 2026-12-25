"""Benchmark items cut from typed text: where a completion is offered, and where a word was just typed.

    python -m makes_sense.eval.items --task complete --text eval.txt --source <name> --n 1000 --seed 1 --out items.jsonl

Any text works, so the same generator makes fresh items from text the model has never seen. Each line is a
separate stretch of typing; a context never reaches back past its line's start.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from random import Random

from makes_sense import jsonl
from makes_sense.eval.slips import slip
from makes_sense.tasks import COMPLETE, FIX
from makes_sense.text import fixable_words, typeable_lines

MAX_CONTEXT = 256  # characters of the line before the cut that a model is shown
TRUTH_CHARS = 64  # characters after a completion cut that count as the truth
SLIP_SHARE = 0.5  # share of fix items with a slip; scoring reweights to a realistic rate


@dataclass(frozen=True)
class Item:
    id: str
    task: str
    source: str
    context: str  # the line typed so far
    truth: str  # complete: the text that really came next; fix: the word as meant
    typed: str = ""  # fix: the last word as typed (equal to `truth` when there is no slip)
    kind: str = ""  # fix: the kind of slip, empty when there is none


def clip_context(context: str, max_context: int) -> str:
    """The last `max_context` characters of `context`, starting at a word if it had to be cut.

    Nothing is left when the cut falls inside a last word that a space follows, unlike in student/rows._tail. The
    eval sets are frozen, and rebuilding them must give the same items, so this rule stays as it is.
    """
    if len(context) <= max_context:
        return context
    clipped = context[-max_context:]
    return clipped[clipped.find(" ") + 1 :] if " " in clipped else clipped


def completion_cuts(line: str) -> list[int]:
    """Where a completion can be offered: right after a space, or inside a word.

    Not at the end of a word before its space: a suggestion there would have to start with the space,
    which a chat model's reply cannot reliably carry.
    """
    return [
        cut
        for cut in range(1, len(line))
        if (line[cut - 1] == " " and line[cut] != " ") or (line[cut - 1].isalpha() and line[cut].isalpha())
    ]


def complete_item(line: str, rng: Random, item_id: str, source: str, max_context: int = MAX_CONTEXT) -> Item | None:
    cuts = completion_cuts(line)
    if not cuts:
        return None
    cut = rng.choice(cuts)
    return Item(item_id, COMPLETE, source, clip_context(line[:cut], max_context), line[cut : cut + TRUTH_CHARS])


def fix_item(
    line: str, rng: Random, item_id: str, source: str, slip_share: float = SLIP_SHARE, max_context: int = MAX_CONTEXT
) -> Item | None:
    """A word of `line` just typed and followed by a space, with a slip in it `slip_share` of the time.

    Only `fixable_words` are asked about, with or without a slip, so the word an item asks about is exactly the
    last space-separated word of its context.
    """
    words = fixable_words(line)
    if not words:
        return None
    match = rng.choice(words)
    word = match.group()
    typed, kind = slip(word, rng) if rng.random() < slip_share else (word, "")
    context = clip_context(line[: match.start()] + typed + " ", max_context)
    return Item(item_id, FIX, source, context, word, typed, kind)


def make_items(lines: Sequence[str], task: str, n: int, seed: int, source: str) -> list[Item]:
    """`n` items for `task`, at most one per line, from lines drawn in an order fixed by `seed`.

    Only `complete` and `fix` items are cut from text; guard items come from labelled messages (see build.py).
    """
    if task not in (COMPLETE, FIX):
        raise ValueError(f"items for {task!r} are not cut from text")
    rng = Random(f"{source}:{task}:{seed}")
    order = list(range(len(lines)))
    rng.shuffle(order)
    items: list[Item] = []
    for index in order:
        if len(items) == n:
            break
        item_id = f"{source}:{task}:{seed}:{len(items)}"
        make = complete_item if task == COMPLETE else fix_item
        item = make(lines[index], rng, item_id, source)
        if item is not None:
            items.append(item)
    return items


def write_items(items: Iterable[Item], path: Path) -> None:
    jsonl.write(path, map(asdict, items))


def item_of(row: dict) -> Item:
    """The item `row` holds; a row may say more than an item does, as student/inputs.py's do."""
    return Item(**{field.name: row[field.name] for field in fields(Item) if field.name in row})


def read_items(path: Path) -> list[Item]:
    return [item_of(row) for row in jsonl.read(path)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--task", choices=(COMPLETE, FIX), required=True)
    parser.add_argument(
        "--text", type=Path, nargs="+", required=True, help="plain text files; one stretch of typing per line"
    )
    parser.add_argument("--source", required=True, help="name of the text's source, kept in every item")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lines = list(typeable_lines(path.read_text() for path in args.text))
    items = make_items(lines, args.task, args.n, args.seed, args.source)
    write_items(items, args.out)
    sys.stdout.write(f"{len(items)} {args.task} items from {len(lines)} lines -> {args.out}\n")
    if task_short := args.n - len(items):
        sys.stdout.write(f"warning: {task_short} fewer than asked; the text has too few usable lines\n")


if __name__ == "__main__":
    main()
