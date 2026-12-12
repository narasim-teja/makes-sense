"""Tune the student's --mode lm rules on held-out lines, never on benchmark items.

    python -m makes_sense.student.tune --model <checkpoint> --words words.txt \
        --held-out train/complete-candidates.jsonl --student-lines student/lines.jsonl --out tune.json

The held-out text is the teacher's completion cuts (data/sft.py): context and truth cut from the training lines
left after the student's lines were set aside, so the student never trained on them, and filtered against the eval
sources like every training line. Fix items are made from them with the benchmark's own generator; the grid is
scored with score.py, and the setting with the best headline wins.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from makes_sense.data.contamination import SHARED_START
from makes_sense.eval.items import MAX_CONTEXT, Item, make_items
from makes_sense.eval.score import score_complete, score_fix
from makes_sense.student.predict import Student, choose_completion, choose_fix, kind_odds
from makes_sense.tasks import COMPLETE, FIX, last_word

N_COMPLETE, N_FIX = 4000, 10000
SLIP_RATE_GRID = (0.875, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)  # 7/8 with even odds weighs no prior: the rule before
FAR_ODDS_GRID = (1.0, 0.3, 0.1, 0.03)  # odds of an unlikely slip kind against each likely one's 1
FIX_AT_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
MIN_FIX_LETTERS_GRID = (1, 2, 3, 4)
MIN_GAIN_GRID = (0.0, 0.25, 0.5, 1.0, 2.0)
LISTED_WORDS_GRID = (False, True)
UNCLIPPED = MAX_CONTEXT - 56  # a context this short was never clipped, so it starts at its line's start


def held_out(candidates: Path, student_lines: Path) -> tuple[list[Item], list[str], int]:
    """Completion items and line starts for fix items, from the teacher's cuts that start at their line's start,
    and how many cuts were left out for starting as a student line does (WildChat repeats templated prompts)."""
    rows = [json.loads(line) for line in candidates.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if len(row["context"]) < UNCLIPPED]
    by_start: dict[str, list[str]] = {}
    for line in (json.loads(line)["line"] for line in student_lines.read_text().splitlines() if line.strip()):
        by_start.setdefault(line[:20], []).append(line[:SHARED_START])
    kept = []
    for row in rows:
        start = (row["context"] + row["truth"])[:SHARED_START]
        if not any(line.startswith(start) for line in by_start.get(start[:20], ())):
            kept.append(row)
    complete = [
        Item(f"held-out:{COMPLETE}:{i}", COMPLETE, "held-out", row["context"], row["truth"])
        for i, row in enumerate(kept[:N_COMPLETE])
    ]
    return complete, [row["context"] + row["truth"] for row in kept[N_COMPLETE:]], len(rows) - len(kept)


def shortest_kept(
    found: tuple[list[str], list[float]] | None, min_letters: int
) -> tuple[list[str], list[float]] | None:
    """fix_candidates' answer without the candidates shorter than `min_letters`: the same as asking it for those, since
    each word is scored on its own and the window is cut for the longest, never a dropped shorter one."""
    if found is None:
        return None
    candidates, logps = found
    kept = [i for i, w in enumerate(candidates) if len(w) >= min_letters]
    return ([candidates[i] for i in kept], [logps[0], *(logps[1 + i] for i in kept)]) if kept else None


def tune_fix(student: Student, items: list[Item]) -> list[dict]:
    """score.py's fix report for every setting of the grid, best headline first."""
    every = [student.fix_candidates(item.context, min_letters=1) for item in items]
    report = []
    for shortest in MIN_FIX_LETTERS_GRID:
        found = [shortest_kept(f, shortest) for f in every]
        for slip_rate, far, sure in itertools.product(SLIP_RATE_GRID, FAR_ODDS_GRID, FIX_AT_GRID):
            odds = kind_odds(far)
            words = [
                last_word(item.context)
                if f is None
                else choose_fix(last_word(item.context), *f, slip_rate=slip_rate, kind_odds=odds, sure=sure)
                for item, f in zip(items, found, strict=True)
            ]
            setting = {"slip_rate": slip_rate, "far_odds": far, "fix_at": sure, "min_fix_letters": shortest}
            report.append({**setting, **score_fix(items, words)})
    return sorted(report, key=lambda row: -row["headline"])


def tune_complete(student: Student, items: list[Item]) -> list[dict]:
    """score.py's completion report for every setting of the grid, best headline first."""
    report = []
    for listed_words in LISTED_WORDS_GRID:
        steps = [student.rollout(item.context, listed_words=listed_words) for item in items]
        for min_gain, whole_words in itertools.product(MIN_GAIN_GRID, (False, True)):
            offers = [choose_completion(s, min_gain=min_gain, whole_words=whole_words) for s in steps]
            setting = {"min_gain": min_gain, "whole_words": whole_words, "listed_words": listed_words}
            report.append({**setting, **score_complete(items, offers)})
    return sorted(report, key=lambda row: -row["headline"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True, help="the teacher's complete-candidates.jsonl")
    parser.add_argument("--student-lines", type=Path, required=True, help="the lines the student trained on")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    student = Student(args.model, set(args.words.read_text().split()))
    complete, lines, left_out = held_out(args.held_out, args.student_lines)
    fixes = make_items(lines, FIX, N_FIX, args.seed, "held-out")
    report = {
        "left_out_for_a_shared_start": left_out,
        "fix_items": len(fixes),
        "complete_items": len(complete),
        "fix": tune_fix(student, fixes),
        "complete": tune_complete(student, complete),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    best = {task: report[task][0] for task in ("fix", "complete")}
    sys.stdout.write(json.dumps(best, indent=2) + "\n")


if __name__ == "__main__":
    main()
