"""Score the backlight: how often the key typed next is among the brightest letter keys.

    python -m makes_sense.student.light --model <checkpoint> --words words.txt --lines student/lines.jsonl \
        --items eval_sets --out light.json

Every completion item of the benchmark whose next character is a letter is one keystroke to light for. A lighter
gives the 26 letter keys a probability each; the report gives the share of keystrokes whose key was the brightest
(top 1) or among the 3 or 5 brightest, the log-loss over the 26 letters, and how well the brightest key's
probability matches how often it was right (expected calibration error, 10 bins). Lighters: the student as the
firmware lights it (kb_light), the student with letters that continue no listed word turned off, and three without
a model: letter frequency, the letter after the character before, and the words of the list that continue the
word being typed, weighted by Zipf's law on their rank.
"""

from __future__ import annotations

import argparse
import json
import math
import string
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from makes_sense.eval.items import read_items
from makes_sense.student.predict import Student
from makes_sense.student.rows import MAX_ANSWER, typed_window
from makes_sense.student.symbols import CONTEXT, SYMBOLS
from makes_sense.tasks import COMPLETE

LETTERS = string.ascii_lowercase
TOPS = (1, 3, 5)
BINS = 10

Lighter = Callable[[str], list[float]]


def partial_word(context: str) -> str:
    """The letters typed so far of the word in progress, in lower case; empty after a space or a mark."""
    tail = ""
    for ch in reversed(context.lower()):
        if ch not in LETTERS:
            break
        tail = ch + tail
    return tail


def keystrokes(items_dir: Path) -> list[tuple[str, str]]:
    """(context, next letter) for every completion item whose truth starts with a letter."""
    found = []
    for path in sorted(items_dir.glob("complete-*-seed*.jsonl")):
        for item in read_items(path):
            first = item.truth[:1].lower()
            if item.task == COMPLETE and first and first in LETTERS:
                found.append((item.context, first))
    return found


def student_lighter(student: Student) -> Lighter:
    """The student's next-symbol probabilities of a to z, on the window the firmware reads (kb_light)."""
    first = SYMBOLS.index("a")

    @torch.no_grad()
    def light(context: str) -> list[float]:
        ids = student.tok(typed_window(context, CONTEXT - 1 - MAX_ANSWER), add_special_tokens=False)["input_ids"]
        probs = torch.softmax(student.model(torch.tensor([ids])).logits[0, -1], -1)
        return [float(p) for p in probs[first : first + 26]]

    return light


def prefix_lighter(ranked: Sequence[str]) -> Lighter:
    """Letters that continue the word in progress, each weighted by the listed words it leads to (1 / rank)."""
    weight: dict[str, Counter] = {}
    for rank, word in enumerate(ranked, 1):
        for i in range(len(word)):
            if word[i] in LETTERS:
                weight.setdefault(word[:i], Counter())[word[i]] += 1 / rank

    def light(context: str) -> list[float]:
        counts = weight.get(partial_word(context), Counter())
        return [counts[ch] for ch in LETTERS]

    return light


def masked_lighter(model: Lighter, prefix: Lighter) -> Lighter:
    """`model` with the letters `prefix` gives no weight turned off, unless that would turn every key off."""

    def light(context: str) -> list[float]:
        probs, allowed = model(context), prefix(context)
        if not any(allowed):
            return probs
        return [p if a > 0 else 0.0 for p, a in zip(probs, allowed, strict=True)]

    return light


def frequency_lighters(lines: Sequence[str]) -> tuple[Lighter, Lighter]:
    """Letter frequency, and the letter after the character before (add-one smoothed), from the student's lines."""
    single, after = Counter(), {}
    for line in lines:
        low = line.lower()
        for before, ch in zip(" " + low[:-1], low, strict=True):
            if ch in LETTERS:
                single[ch] += 1
                after.setdefault(before, Counter())[ch] += 1

    def unigram(context: str) -> list[float]:
        return [single[ch] for ch in LETTERS]

    def bigram(context: str) -> list[float]:
        counts = after.get(context[-1:].lower() or " ", Counter())
        return [counts[ch] + 1 for ch in LETTERS]

    return unigram, bigram


def score_light(lighter: Lighter, strokes: Sequence[tuple[str, str]]) -> dict:
    hits = dict.fromkeys(TOPS, 0)
    loss, lit, bins = 0.0, 0.0, [[0, 0.0, 0] for _ in range(BINS)]  # count, confidence sum, right
    for context, letter in strokes:
        raw = lighter(context)
        total = sum(raw)
        probs = [p / total for p in raw] if total > 0 else [1 / 26] * 26
        order = sorted(range(26), key=lambda i: -probs[i])
        rank = order.index(LETTERS.index(letter))
        for top in TOPS:
            hits[top] += rank < top
        loss -= math.log(max(probs[LETTERS.index(letter)], 1e-9))
        lit += sum(p >= 0.05 for p in probs)
        best = probs[order[0]]
        cell = bins[min(int(best * BINS), BINS - 1)]
        cell[0] += 1
        cell[1] += best
        cell[2] += rank == 0
    n = len(strokes)
    ece = sum(abs(c[1] - c[2]) for c in bins if c[0]) / n
    return {
        **{f"top{top}": hits[top] / n for top in TOPS},
        "log_loss": loss / n,
        "calibration_error": ece,
        "keys_at_5_percent": lit / n,
        "keystrokes": n,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True, help="the keyboard's words, most frequent first")
    parser.add_argument("--lines", type=Path, required=True, help="the student's training lines")
    parser.add_argument("--items", type=Path, required=True, help="folder of the benchmark's sets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    ranked = args.words.read_text().split()
    lines = [json.loads(line)["line"] for line in args.lines.read_text().splitlines() if line.strip()]
    strokes = keystrokes(args.items)
    student = student_lighter(Student(args.model, set(ranked)))
    prefix = prefix_lighter(ranked)
    unigram, bigram = frequency_lighters(lines)
    lighters = {
        "letter frequency": unigram,
        "after the character before": bigram,
        "word list prefix": prefix,
        "student (firmware)": student,
        "student, word-list mask": masked_lighter(student, prefix),
    }
    report = {name: score_light(lighter, strokes) for name, lighter in lighters.items()}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    columns = ("top1", "top3", "top5", "log_loss", "calibration_error", "keys_at_5_percent")
    sys.stdout.write("| lighter | " + " | ".join(columns) + " |\n|---|" + "---|" * len(columns) + "\n")
    for name, row in report.items():
        sys.stdout.write(f"| {name} | " + " | ".join(f"{row[c]:.3f}" for c in columns) + " |\n")
    sys.stdout.write(f"{len(strokes)} keystrokes\n")


if __name__ == "__main__":
    main()
