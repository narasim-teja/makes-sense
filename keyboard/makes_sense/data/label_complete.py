"""Label completion cuts with what to suggest, or <skip>, from the pass-1 teacher's own reliability.

    python -m makes_sense.data.label_complete --candidates train/complete-candidates.jsonl \
        --base-url http://localhost:8000/v1 --model m --out train/complete.jsonl

The pass-1 teacher (SFT on the real continuations, never <skip>) answers each cut SAMPLES times at temperature 1,
through the benchmark's own messages. Each answer the keyboard could give (the rest of the word in progress, or
the whole target of two words) is right with the share of samples that start with it. The label is the answer
with the best expected keystrokes under the benchmark's scoring (score.py): a right suggestion saves its length
less one, a wrong one costs PENALTY, silence costs nothing. So the label is <skip> exactly where the teacher's
suggestion would lose keystrokes on average: it learns to stay silent where it does not know, as in R-Tuning
(Zhang et al., 2023). The base model cannot do this job: read as plain text, an instruction-tuned Gemma answers
like an assistant, and a prompt that ends inside a word splits into tokens it never saw there.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from makes_sense import chat, jsonl
from makes_sense.eval.score import DEFAULT_PENALTY, expected_keystrokes
from makes_sense.tasks import COMPLETE, SKIP, messages, read_reply, training_row

SAMPLES = 16


def first_word(target: str) -> str:
    """The rest of the word in progress, or the next word after a space: the target up to its first space."""
    return target.split(" ", 1)[0] if " " in target.strip(" ") else target


def choose(target: str, samples: Sequence[str], penalty: float = DEFAULT_PENALTY) -> tuple[str, float]:
    """The answer with the best expected keystrokes, and that expectation; SKIP (0) when nothing beats silence."""
    best, best_value = SKIP, 0.0
    for answer in dict.fromkeys((first_word(target), target)):
        if len(answer) < 2:
            continue
        right = sum(s.startswith(answer) for s in samples) / len(samples)
        value = expected_keystrokes(answer, right, penalty)
        if value > best_value:
            best, best_value = answer, value
    return best, best_value


def sample(base_url: str, model: str, context: str, seed: int) -> list[str]:
    """SAMPLES suggestions for `context` at temperature 1, as the keyboard would read them ("" for silence)."""
    drawn = chat.choices(
        base_url, model, messages(COMPLETE, context), timeout=300, n=SAMPLES, temperature=1.0, seed=seed
    )
    return [read_reply(COMPLETE, context, choice["message"]["content"] or "") or "" for choice in drawn]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    candidates = jsonl.read(args.candidates)
    with ThreadPoolExecutor(args.workers) as pool:
        drawn = list(
            pool.map(
                lambda pair: sample(args.base_url, args.model, pair[1]["context"], args.seed + pair[0]),
                enumerate(candidates),
            )
        )
    chosen, rows = Counter(), []
    for candidate, samples in zip(candidates, drawn, strict=True):
        answer, _ = choose(candidate["target"], samples)
        kind = "skip" if answer == SKIP else ("target" if answer == candidate["target"] else "word")
        chosen[kind] += 1
        rows.append(training_row(COMPLETE, candidate["context"], answer, kind, "typed"))
    jsonl.write(args.out, rows)
    sys.stdout.write(json.dumps({"rows": len(candidates), "labels": dict(chosen)}) + "\n")


if __name__ == "__main__":
    main()
