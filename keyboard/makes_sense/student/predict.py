"""Score a student on the benchmark: its decision rules, as the keyboard applies them.

    python -m makes_sense.student.predict --mode lm --model <checkpoint> --words words.txt --items <set>.jsonl \
        --out <preds>.jsonl

--mode jobs asks through the control symbols, as students A, B and C were trained:
complete: stay silent at a sentence start (the student cannot know the capital) or when <n> is likely after
  <c>; otherwise extend greedily and offer the prefix with the best expected keystrokes under score.py's rule:
  chance right times (length less one) minus chance wrong times the penalty, if that is above zero.
fix: a listed word is left alone; otherwise the student weighs keeping the word (<n> after <f>) against each
  listed word one edit away that shares its first letter, and fixes only when one is at least SURE likely.
guard: hold when <h> after <g> is at least HOLD_AT likely.
--mode lm, the keyboard's, completes and fixes through the language model alone (complete_lm, fix_lm), by the rules
choose_completion and choose_fix, whose values were tuned on held-out lines (student/tune.py). With LISTED_WORDS a
suggestion finishes the word in progress only as a listed word (listed_completions, Student.rollout).
The student reads lower case; capitals are put back from what was typed, as the firmware does.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from makes_sense import jsonl
from makes_sense.eval.items import Item, read_items
from makes_sense.eval.score import expected_keystrokes
from makes_sense.student.edits import DOUBLED, EDIT_KINDS, EXTRA_NEAR, MISSING, NEAR_KEY, SWAPPED, edit_kind, one_edit
from makes_sense.student.rows import MAX_ANSWER, clean, typed_window, window
from makes_sense.student.symbols import BOS, COMPLETE, CONTEXT, EOS, FIX, GUARD, HOLD, NOTHING, PAD, UNK
from makes_sense.tasks import COMPLETE as COMPLETE_TASK
from makes_sense.tasks import FIX as FIX_TASK
from makes_sense.tasks import HOLD as HOLD_DECISION
from makes_sense.tasks import SEND, last_word

SKIP_AT = 0.5  # stay silent when <n> after <c> is at least this likely
SURE = 0.5
HOLD_AT = 0.5
# fix_lm, a noisy channel: an unlisted typed word is a slip with chance SLIP_RATE, of each kind with its share of
# SLIP_KIND_ODDS, and is fixed when the best candidate holds at least FIX_AT of the posterior; a candidate shorter
# than MIN_FIX_LETTERS is never weighed (one edit is too much of a short word to tell a slip from an unlisted word).
# complete_lm offers the prefix with the best expected keystrokes when they exceed MIN_GAIN and, with WHOLE_WORDS,
# only a prefix that ends where a word does. With LISTED_WORDS, a rollout inside a word that at most MAX_LISTED listed
# words start like only writes symbols that keep one of them reachable, each step's chance renormalised over those
# symbols. Every value but MAX_LISTED was tuned on held-out lines with student/tune.py.
SLIP_RATE = 0.01
LIKELY_SLIPS = (NEAR_KEY, SWAPPED, MISSING, DOUBLED, EXTRA_NEAR)
FAR_ODDS = 0.03  # a far key, or an extra one touching neither letter beside it, against each likely slip's 1
FIX_AT = 0.9
MIN_FIX_LETTERS = 2
MIN_GAIN = 0.0
WHOLE_WORDS = False
LISTED_WORDS = True
MAX_LISTED = 32
_IN_WORD = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'")


def kind_odds(far: float) -> dict[str, float]:
    """Each edit kind's odds: 1 for a likely slip, `far` for any other."""
    return {kind: 1.0 if kind in LIKELY_SLIPS else far for kind in EDIT_KINDS}


SLIP_KIND_ODDS = MappingProxyType(kind_odds(FAR_ODDS))


@dataclass(frozen=True)
class Rules:
    """The --mode lm decision values; the defaults are the keyboard's, and `read` takes a student's own from
    tune.py's report (its best fix and completion settings)."""

    slip_rate: float = SLIP_RATE
    far_odds: float = FAR_ODDS
    fix_at: float = FIX_AT
    min_gain: float = MIN_GAIN
    whole_words: bool = WHOLE_WORDS
    listed_words: bool = LISTED_WORDS
    min_fix_letters: int = MIN_FIX_LETTERS

    @classmethod
    def read(cls, path: Path) -> Rules:
        """A report from before tune.py tried listed words or a shortest fix holds no `listed_words` or
        `min_fix_letters`: its rules used neither."""
        report = json.loads(path.read_text())
        fix, complete = report["fix"][0], report["complete"][0]
        return cls(
            fix["slip_rate"],
            fix["far_odds"],
            fix["fix_at"],
            complete["min_gain"],
            complete["whole_words"],
            complete.get("listed_words", False),
            fix.get("min_fix_letters", 1),
        )


def recase(word: str, like: str) -> str:
    """`word` with the capitals of `like`: all capitals, a first capital, or none."""
    if len(like) > 1 and like.isupper():
        return word.upper()
    return word[:1].upper() + word[1:] if like[:1].isupper() else word


def fix_scores(
    typed: str,
    candidates: Sequence[str],
    logps: Sequence[float],
    slip_rate: float = SLIP_RATE,
    kind_odds: Mapping[str, float] = SLIP_KIND_ODDS,
) -> list[float]:
    """The log-weight of keeping `typed`, then of each candidate, up to one constant.

    `logps` are the language model's log-probabilities of `typed` in lower case and then of each candidate, each
    with the space after it. Keeping weighs in 1 - `slip_rate`; a candidate weighs in `slip_rate` times its kind's
    share of `kind_odds`, the kind being the slip that turns it into `typed`.
    """
    total = sum(kind_odds.values())
    return [logps[0] + math.log1p(-slip_rate)] + [
        logp + math.log(slip_rate * kind_odds[edit_kind(word, typed.lower())] / total)
        for word, logp in zip(candidates, logps[1:], strict=True)
    ]


def choose_fix(
    typed: str,
    candidates: Sequence[str],
    logps: Sequence[float],
    slip_rate: float = SLIP_RATE,
    kind_odds: Mapping[str, float] = SLIP_KIND_ODDS,
    sure: float = FIX_AT,
) -> str:
    """`typed` as typed, or the candidate it is a slip of, in its capitals, when that candidate holds at least
    `sure` of the posterior (fix_scores)."""
    scores = fix_scores(typed, candidates, logps, slip_rate, kind_odds)
    top = max(scores)
    shares = [math.exp(score - top) for score in scores]
    best = max(range(len(shares)), key=shares.__getitem__)
    return typed if best == 0 or shares[best] / sum(shares) < sure else recase(candidates[best - 1], typed)


def ends_word(text: str, after: str) -> bool:
    """Whether `text`, followed by `after` (empty at the end of the line), stops where a word stops."""
    return text[-1:] not in _IN_WORD or after[:1] not in _IN_WORD


def word_in_progress(context: str) -> str:
    """The word the cursor is in, in lower case: the letters and apostrophes `context` ends with, as the model reads
    it (rows.clean), from the first letter (an opening quote is not part of the word)."""
    text = clean(context)
    start = len(text)
    while start and text[start - 1] in _IN_WORD:
        start -= 1
    return text[start:].lstrip("'").lower()


def listed_completions(words: Sequence[str], prefix: str) -> list[str] | None:
    """The words of sorted `words` that start with `prefix`, or None when more than MAX_LISTED do."""
    start = bisect.bisect_left(words, prefix)
    end = start
    while end < len(words) and words[end].startswith(prefix):
        end += 1
        if end - start > MAX_LISTED:
            return None
    return list(words[start:end])


def choose_completion(
    steps: Sequence[tuple[str, float, bool]], min_gain: float = MIN_GAIN, whole_words: bool = WHOLE_WORDS
) -> str | None:
    """The prefix to offer from a greedy rollout, or None for silence.

    `steps` holds each prefix with its chance of being right and whether it ends a word. The one worth most
    (score.expected_keystrokes) is offered when it is worth more than `min_gain`.
    """
    best, best_value = None, min_gain
    for text, chance, at_word_end in steps:
        if whole_words and not at_word_end:
            continue
        value = expected_keystrokes(text, chance)
        if value > best_value:
            best, best_value = text, value
    return best


class Student:
    def __init__(self, path: Path, words: set[str], rules: Rules = Rules()) -> None:  # noqa: B008  (frozen)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        self.words = words
        self.sorted_words = sorted(words)
        self.rules = rules
        controls = (PAD, BOS, COMPLETE, FIX, GUARD, NOTHING, HOLD, UNK)
        self.id = {s: self.tok.convert_tokens_to_ids(s) for s in (*controls, EOS)}
        # A suggestion holds only typed characters: any other symbol ends it, as end-of-text does.
        self.stop = {self.id[s] for s in controls} | {self.tok.convert_tokens_to_ids("0")}
        vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.letter_id = {s: i for i, s in enumerate(vocab) if len(s) == 1 and s in _IN_WORD}
        self.in_word = torch.zeros(len(vocab), dtype=torch.bool)
        self.in_word[list(self.letter_id.values())] = True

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
            value = expected_keystrokes(text, chance)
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

    def _only_listed(self, probs: torch.Tensor, word: str, listed: Sequence[str]) -> torch.Tensor:
        """`probs` over the symbols that keep a word of `listed` reachable after `word`, renormalised: the
        letters they continue with, and any symbol that ends a word if `word` is one of them."""
        keep = ~self.in_word if word in listed else torch.zeros_like(self.in_word)
        for w in listed:
            if len(w) > len(word) and w.startswith(word):
                keep[self.letter_id[w[len(word)]]] = True
        kept = probs * keep
        return kept / kept.sum()

    def rollout(self, context: str, listed_words: bool = LISTED_WORDS) -> list[tuple[str, float, bool]]:
        """The language model's greedy continuation of `context`, without <c>: each prefix, its chance (the
        model's probability of it) and whether it ends a word. Empty at a sentence start.

        With `listed_words`, the rest of the word in progress is written only toward a listed word while at most
        MAX_LISTED start like it, those steps' chances renormalised over what the list allows; the rollout is
        empty when no listed word starts like it."""
        before = context.rstrip()
        if not before or (context.endswith(" ") and before[-1] in ".?!"):
            return []
        word = word_in_progress(context)
        listed = listed_completions(self.sorted_words, word) if listed_words and word else None
        if listed == []:
            return []
        ids = self._ids(typed_window(context, CONTEXT - 1 - MAX_ANSWER))
        out, chances = [], [1.0]
        for _ in range(MAX_ANSWER + 1):  # one more step reads what follows the longest prefix
            probs = self._next(ids + out)
            if listed is not None:
                probs = self._only_listed(probs, word, listed)
            token = int(torch.argmax(probs))
            if token == self.id[EOS] or token in self.stop or len(out) == MAX_ANSWER:
                break
            chances.append(chances[-1] * float(probs[token]))
            out.append(token)
            if listed is not None and self.in_word[token]:
                word += self.tok.convert_ids_to_tokens(token)
            else:
                listed = None  # the word in progress has ended; the rest runs free
        texts = [self.tok.decode(out[:k]) for k in range(1, len(out) + 1)]
        follows = [self.tok.decode([t]) for t in [*out, token][1:]]
        return [
            (text, chance, ends_word(text, follow))
            for text, chance, follow in zip(texts, chances[1:], follows, strict=True)
        ]

    def complete_lm(self, context: str) -> str | None:
        r = self.rules
        steps = self.rollout(context, listed_words=r.listed_words)
        return choose_completion(steps, min_gain=r.min_gain, whole_words=r.whole_words)

    def fix_candidates(self, context: str, min_letters: int = MIN_FIX_LETTERS) -> tuple[list[str], list[float]] | None:
        """Without <f>: the listed words of at least `min_letters` one edit away from the typed word that share
        its first letter, and the language model's log-probabilities of the typed word in lower case and of each
        candidate, with the space after it, following the text before it. None when the typed word is listed, not
        all letters, or has no candidate."""
        typed = last_word(context)
        low = typed.lower()
        if low in self.words or not low.isalpha():
            return None
        candidates = sorted(w for w in one_edit(low) if w in self.words and w[:1] == low[:1] and len(w) >= min_letters)
        if not candidates:
            return None
        before = context[: len(context.rstrip(" ")) - len(typed)]
        words = [low, *candidates]
        ids = self._ids(typed_window(before, CONTEXT - 2 - max(map(len, words))))
        return candidates, [self._logp(ids, self._ids(w + " ")) for w in words]

    def fix_lm(self, context: str) -> str:
        typed = last_word(context)
        r = self.rules
        found = self.fix_candidates(context, min_letters=r.min_fix_letters)
        if found is None:
            return typed
        return choose_fix(typed, *found, slip_rate=r.slip_rate, kind_odds=kind_odds(r.far_odds), sure=r.fix_at)

    def guard(self, message: str) -> str:
        ids = self._ids(window(message, CONTEXT - 3) + GUARD)
        return HOLD_DECISION if self._next(ids)[self.id[HOLD]] >= HOLD_AT else SEND

    def decide(self, item: Item, mode: str) -> str | None:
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
    parser.add_argument("--rules", type=Path, help="tune.py's report for this student; default: the keyboard's rules")
    parser.add_argument(
        "--mode",
        choices=("jobs", "lm"),
        required=True,
        help="jobs: complete and fix through <c> and <f>; lm: through the language model alone, as the keyboard does",
    )
    args = parser.parse_args(argv)
    rules = Rules.read(args.rules) if args.rules else Rules()
    student = Student(args.model, set(args.words.read_text().split()), rules)
    items = read_items(args.items)
    outputs = ((item, student.decide(item, args.mode)) for item in items)
    jsonl.write(args.out, ({"id": item.id, "task": item.task, "reply": out, "output": out} for item, out in outputs))
    sys.stdout.write(f"{len(items)} predictions (student {args.model.name}) -> {args.out}\n")


if __name__ == "__main__":
    main()
