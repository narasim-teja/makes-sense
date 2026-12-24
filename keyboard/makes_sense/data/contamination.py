"""Overlap between training text and eval text: any run of 8 words in common, and identical whole messages.

    python -m makes_sense.data.contamination --train train/*.jsonl --eval eval_sets

Text is compared lower-cased with punctuation dropped, so text that differs only in case or commas still counts
as the same. Identical text counts only between whole messages or lines (guard messages, source lines): two
prefixes cut from different lines, such as "What is the ", are the same by chance, not by contamination.
The training builder drops every line that overlaps the eval sources; this command checks the result from the
files alone, so anyone can rerun it on the published data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

WORDS = 8
SHARED_START = 32  # characters of a line's start that another text may not begin with
_NOT_WORD = re.compile(r"[^a-z0-9]+")


def normal(text: str) -> str:
    return _NOT_WORD.sub(" ", text.lower()).strip()


def _key(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def grams(text: str, n: int = WORDS) -> set[int]:
    words = normal(text).split()
    return {_key(" ".join(words[i : i + n])) for i in range(len(words) - n + 1)}


class Index:
    """The eval side, kept as hashes of every 8-word run and of each whole message or line."""

    def __init__(self, texts: Iterable[tuple[str, bool]]) -> None:
        self.whole: set[int] = set()
        self.grams: set[int] = set()
        for text, whole in texts:
            if whole:
                self.whole.add(_key(normal(text)))
            self.grams |= grams(text)

    def overlaps(self, text: str, whole: bool) -> bool:
        """Whether `text` shares an 8-word run with the eval side, or, if `whole`, is a whole eval message."""
        return (whole and _key(normal(text)) in self.whole) or not self.grams.isdisjoint(grams(text))


class Starts:
    """The starts of a set of lines: a text begins like one when it starts with that line's first SHARED_START
    characters, or with all of a shorter line. WildChat repeats templated prompts, which share starts, not 8-grams."""

    def __init__(self, lines: Iterable[str]) -> None:
        self.starts = {line[:SHARED_START] for line in lines}
        self.lengths = sorted({len(start) for start in self.starts})

    def begins(self, text: str) -> bool:
        return any(text[:n] in self.starts for n in self.lengths if n <= len(text))


def row_texts(row: dict) -> list[tuple[str, bool]]:
    """The typed text of an SFT row or a benchmark item, each with whether it is a whole message.

    An SFT row's text is what sits inside its <text> tags (then with its answer); the task instructions are
    left out, since every row and every eval prompt shares them. Only guard messages are whole: completion and
    fix contexts are prefixes of a line.
    """
    if "prompt" in row:
        user, answer = row["prompt"][0]["content"], row["prompt"][-1]["content"]
        typed = user.rsplit("<text>", 1)[-1].rsplit("</text>", 1)[0]  # the instructions name the tags too
        return [(typed, True)] if row.get("task") == "guard" else [(typed, False), (typed + answer, False)]
    if row.get("task") == "guard":
        return [(row["context"], True)]
    return [(row["context"], False), (row["context"] + row["truth"], False)]


def _read(paths: Iterable[Path]) -> list[dict]:
    return [json.loads(line) for path in paths for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="training JSONL files")
    parser.add_argument("--eval", type=Path, required=True, help="the eval sets folder")
    args = parser.parse_args(argv)
    eval_rows = _read(sorted(args.eval.glob("*-seed*.jsonl")))
    index = Index(pair for row in eval_rows for pair in row_texts(row))
    train_rows = _read(args.train)
    hits = sum(any(index.overlaps(text, whole) for text, whole in row_texts(row)) for row in train_rows)
    report = {"train_rows": len(train_rows), "eval_items": len(eval_rows), "train_rows_overlapping_eval": hits}
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
