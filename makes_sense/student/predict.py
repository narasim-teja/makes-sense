"""Score a student on the benchmark: its decision rules, as the keyboard applies them.

    python -m makes_sense.student.predict --model <checkpoint> --words words.txt --items <set>.jsonl --out <preds>.jsonl

complete: stay silent at a sentence start (the student cannot know the capital) or when <n> is likely after
  <c>; otherwise extend greedily and offer the prefix with the best expected keystrokes under score.py's rule:
  chance right times (length less one) minus chance wrong times the penalty, if that is above zero.
fix: a listed word is left alone; otherwise the student weighs keeping the word (<n> after <f>) against each
  listed word one edit away that shares its first letter, and fixes only when one is at least SURE likely.
guard: hold when <h> after <g> is at least HOLD_AT likely.
The student reads lower case; capitals are put back from what was typed, as the firmware does.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from makes_sense.eval.items import Item, read_items
from makes_sense.eval.score import DEFAULT_PENALTY
from makes_sense.student.edits import one_edit
from makes_sense.student.rows import MAX_ANSWER, window
from makes_sense.student.symbols import COMPLETE, CONTEXT, EOS, FIX, GUARD, HOLD, NOTHING, UNK
from makes_sense.tasks import COMPLETE as COMPLETE_TASK
from makes_sense.tasks import FIX as FIX_TASK
from makes_sense.tasks import HOLD as HOLD_DECISION
from makes_sense.tasks import SEND, last_word

SKIP_AT = 0.5  # stay silent when <n> after <c> is at least this likely
SURE = 0.5
HOLD_AT = 0.5


def recase(word: str, like: str) -> str:
    """`word` with the capitals of `like`: all capitals, a first capital, or none."""
    if len(like) > 1 and like.isupper():
        return word.upper()
    return word[:1].upper() + word[1:] if like[:1].isupper() else word


class Student:
    def __init__(self, path: Path, words: set[str]) -> None:
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        self.words = words
        self.id = {s: self.tok.convert_tokens_to_ids(s) for s in (COMPLETE, FIX, GUARD, NOTHING, HOLD, EOS, UNK)}
        self.stop = {self.id[s] for s in (COMPLETE, FIX, GUARD, NOTHING, HOLD, UNK)} | {
            self.tok.convert_tokens_to_ids("0")
        }

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def _next(self, ids: list[int]) -> torch.Tensor:
        logits = self.model(torch.tensor([ids[-CONTEXT:]])).logits[0, -1]
        return torch.softmax(logits, -1)

    @torch.no_grad()
    def _logp(self, ids: list[int], tail: list[int]) -> float:
        """log P(tail | ids), teacher-forced."""
        full = (ids + tail)[-CONTEXT:]
        logp = torch.log_softmax(self.model(torch.tensor([full])).logits[0], -1)
        start = len(full) - len(tail)
        return float(sum(logp[start - 1 + i, t] for i, t in enumerate(tail)))

    def complete(self, context: str) -> str | None:
        before = context.rstrip()
        if not before or (context.endswith(" ") and before[-1] in ".?!"):
            return None
        ids = self._ids(window(context, CONTEXT - 2 - MAX_ANSWER) + COMPLETE)
        probs = self._next(ids)
        if probs[self.id[NOTHING]] >= SKIP_AT:
            return None
        out, chance, best, best_value = [], 1.0, None, 0.0
        for _ in range(MAX_ANSWER):
            probs = self._next(ids + out)
            probs[self.id[NOTHING]] = 0.0
            token = int(torch.argmax(probs))
            if token == self.id[EOS] or token in self.stop:
                break
            chance *= float(probs[token] / probs.sum())
            out.append(token)
            text = self.tok.decode(out)
            value = chance * (len(text) - 1) - (1 - chance) * DEFAULT_PENALTY
            if value > best_value:
                best, best_value = text, value
        if best is None:
            return None
        return best.replace(" i ", " I ") if not best.startswith("i ") else "I" + best[1:].replace(" i ", " I ")

    def fix(self, context: str) -> str:
        typed = last_word(context)
        low = typed.lower()
        if low in self.words or not low.isalpha():
            return typed
        candidates = sorted(w for w in one_edit(low) if w in self.words and w[:1] == low[:1])
        if not candidates:
            return typed
        ids = self._ids(window(context, CONTEXT - 2 - max(map(len, candidates)) - 1) + FIX)
        scores = [self._logp(ids, [self.id[NOTHING]])]
        scores += [self._logp(ids, self._ids(w) + [self.id[EOS]]) for w in candidates]
        top = max(scores)
        shares = [math.exp(s - top) for s in scores]
        best = max(range(len(shares)), key=shares.__getitem__)
        if best == 0 or shares[best] / sum(shares) < SURE:
            return typed
        return recase(candidates[best - 1], typed)

    def complete_lm(self, context: str) -> str | None:
        """Without <c>: the language model's own greedy continuation, offered where its expected keystrokes are
        positive. The chance is the model's probability of the continuation, ending included, not renormalised."""
        before = context.rstrip()
        if not before or (context.endswith(" ") and before[-1] in ".?!"):
            return None
        ids = self._ids(window(context, CONTEXT - 1 - MAX_ANSWER))
        out, chance, best, best_value = [], 1.0, None, 0.0
        for _ in range(MAX_ANSWER):
            probs = self._next(ids + out)
            token = int(torch.argmax(probs))
            if token == self.id[EOS] or token in self.stop:
                break
            chance *= float(probs[token])
            out.append(token)
            text = self.tok.decode(out)
            value = chance * (len(text) - 1) - (1 - chance) * DEFAULT_PENALTY
            if value > best_value:
                best, best_value = text, value
        return best

    def fix_lm(self, context: str) -> str:
        """Without <f>: weigh the typed word against each listed word one edit away by the language model's
        probability of the word and the space after it, following the text before it."""
        typed = last_word(context)
        low = typed.lower()
        if low in self.words or not low.isalpha():
            return typed
        candidates = sorted(w for w in one_edit(low) if w in self.words and w[:1] == low[:1])
        if not candidates:
            return typed
        before = context[: len(context.rstrip(" ")) - len(typed)]
        words = [low, *candidates]
        ids = self._ids(window(before, CONTEXT - 2 - max(map(len, words))))
        scores = [self._logp(ids, self._ids(w + " ")) for w in words]
        top = max(scores)
        shares = [math.exp(s - top) for s in scores]
        best = max(range(len(shares)), key=shares.__getitem__)
        if best == 0 or shares[best] / sum(shares) < SURE:
            return typed
        return recase(words[best], typed)

    def guard(self, message: str) -> str:
        ids = self._ids(window(message, CONTEXT - 3) + GUARD)
        return HOLD_DECISION if self._next(ids)[self.id[HOLD]] >= HOLD_AT else SEND

    def decide(self, item: Item, mode: str = "jobs") -> str | None:
        if item.task == COMPLETE_TASK:
            return self.complete_lm(item.context) if mode == "lm" else self.complete(item.context)
        if item.task == FIX_TASK:
            return self.fix_lm(item.context) if mode == "lm" else self.fix(item.context)
        return self.guard(item.context)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("jobs", "lm"),
        default="jobs",
        help="jobs: complete and fix through <c> and <f>; lm: through the language model alone",
    )
    args = parser.parse_args(argv)
    student = Student(args.model, set(args.words.read_text().split()))
    items = read_items(args.items)
    with args.out.open("w") as out:
        for item in items:
            output = student.decide(item, args.mode)
            out.write(json.dumps({"id": item.id, "task": item.task, "reply": output, "output": output}) + "\n")
    sys.stdout.write(f"{len(items)} predictions (student {args.model.name}) -> {args.out}\n")


if __name__ == "__main__":
    main()
