"""The teacher's training rows, in Halo's SFT format, from training sources only.

    python -m makes_sense.data.sft --out train --seed 0

Writes, in `out`:
  fix.jsonl                  SFT rows: a just-typed word, with a made-up slip in SLIP_SHARE of them
  guard.jsonl                SFT rows: messages to hold or send, in the shares of the eval's GUARD_MIX
  complete-candidates.jsonl  completion cuts with the real continuation; `label_complete` decides on a GPU,
                             from the pass-1 teacher's own samples, which become a continuation and which a <skip>
  complete-pass1.jsonl       SFT rows for pass 1: every cut answered with its real continuation, never <skip>
  rl-prompts.jsonl           prompts with their truth for offline GRPO (rl/sample.py), from lines SFT never sees
  student-lines.jsonl        typed lines for the student alone, which neither teacher step trains on
  student-guard.jsonl        guard messages for the student alone, with their dataset labels
  build.json                 counts, sources, and how many training lines were dropped for overlapping eval text
                             or for holding a private detail

An SFT row is {"prompt": [user, assistant], "task", "kind", "source"}; the user message is exactly what the
benchmark sends (tasks.messages). Every typed line that overlaps the eval sources, or holds someone's credential,
email address or phone number, is dropped first.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from random import Random

from makes_sense.data.contamination import Index
from makes_sense.data.guard import MAX_CHARS, MIN_CHARS, Message
from makes_sense.data.private_details import has_private_detail
from makes_sense.data.sources import SOURCES, WILDCHAT_SHARDS, checksums, fetch
from makes_sense.data.train_text import CLEAN, civil_comments, civil_guard_messages, gretel_messages, wildchat_messages
from makes_sense.eval.build import GUARD_MIX, load_eval_pools
from makes_sense.eval.items import complete_item, fix_item
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD, KEEP, SEND, training_row
from makes_sense.text import typeable_lines

SLIP_SHARE = 0.3  # of fix rows; the benchmark reweights slips to a realistic rate, the teacher sees them more often
RL_SLIP_SHARE = 0.5  # of fix RL prompts: groups with a slip are where answers differ, and so where GRPO learns
TARGET_WORDS = 2  # a completion target runs to the end of this many words (the word in progress counts as one)
CIVIL_TYPED = 100_000  # clean Civil Comments lines added to the typed text, beside WildChat
TRAIN_SOURCES = (*(f"wildchat-{s:02d}" for s in WILDCHAT_SHARDS), "civil-comments", "gretel-pii-train")


def completion_target(truth: str, words: int = TARGET_WORDS) -> str:
    """The start of `truth` up to the end of its `words`-th word, without the space after it."""
    end, seen, inside = 0, 0, False
    for end, char in enumerate(truth, 1):
        if char == " " and inside:
            seen, inside = seen + 1, False
            if seen == words:
                return truth[: end - 1]
        elif char != " ":
            inside = True
    return truth


def _write(rows: Iterable[dict], path: Path) -> int:
    count = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            count += 1
    return count


def typed_lines(index: Index, rng: Random) -> tuple[list[str], dict]:
    """WildChat user lines and clean Civil Comments lines, less every line overlapping the eval or holding a
    private detail."""
    wildchat = list(
        dict.fromkeys(
            typeable_lines(m for s in WILDCHAT_SHARDS for m in wildchat_messages(fetch(f"wildchat-{s:02d}")))
        )
    )
    civil_clean = [text for text, toxicity in civil_comments(fetch("civil-comments")) if toxicity <= CLEAN]
    civil = list(dict.fromkeys(typeable_lines(rng.sample(civil_clean, min(CIVIL_TYPED, len(civil_clean))))))
    found = {"wildchat": wildchat, "civil": civil}
    public = {name: [x for x in lines if not has_private_detail(x)] for name, lines in found.items()}
    kept = {name: [x for x in lines if not index.overlaps(x, whole=True)] for name, lines in public.items()}
    stats = {
        name: {
            "lines": len(lines),
            "dropped_for_private_detail": len(lines) - len(public[name]),
            "dropped_for_eval_overlap": len(public[name]) - len(kept[name]),
        }
        for name, lines in found.items()
    }
    return [*kept["wildchat"], *kept["civil"]], stats


def guard_messages(index: Index, n: int, rng: Random, typed: Sequence[str]) -> tuple[list[Message], dict]:
    """`n` guard messages from the training sources, in the eval's shares less its supportive comments."""
    pool: dict[str, list[Message]] = {kind: [] for kind in GUARD_MIX}
    for m in [*civil_guard_messages(fetch("civil-comments")), *gretel_messages(fetch("gretel-pii-train"))]:
        if m.kind in pool and not index.overlaps(m.text, whole=True):
            pool[m.kind].append(m)
    pool["ordinary"] += [Message(x, False, "ordinary") for x in typed if MIN_CHARS <= len(x) <= MAX_CHARS]
    pool = {kind: list({m.text: m for m in found}.values()) for kind, found in pool.items()}
    kind_words = pool.pop("kind-words")  # the eval's supportive comments have no training twin; ordinary covers them
    shares = {kind: share for kind, share in GUARD_MIX.items() if kind != "kind-words"}
    scale = 1 / sum(shares.values())
    chosen = [
        m
        for kind, share in shares.items()
        for m in rng.sample(pool[kind], min(len(pool[kind]), round(n * share * scale)))
    ]
    rng.shuffle(chosen)
    return chosen, {kind: len(found) for kind, found in pool.items()} | {"kind-words": len(kind_words)}


def rl_prompts(lines: Sequence[str], guards: Sequence[Message], n: int, rng: Random) -> list[dict]:
    """Prompts for offline GRPO with their truth, `n` for each of complete and fix, from lines SFT never saw."""
    prompts = []
    for line in lines[:n]:
        if item := complete_item(line, rng, "rl", "typed"):
            prompts.append({"task": COMPLETE, "context": item.context, "truth": item.truth, "typed": "", "kind": ""})
    for line in lines[n : 2 * n]:
        if item := fix_item(line, rng, "rl", "typed", slip_share=RL_SLIP_SHARE):
            prompts.append(
                {"task": FIX, "context": item.context, "truth": item.truth, "typed": item.typed, "kind": item.kind}
            )
    prompts += [
        {"task": GUARD, "context": m.text, "truth": HOLD if m.hold else SEND, "typed": "", "kind": m.kind}
        for m in guards
    ]
    rng.shuffle(prompts)
    return prompts


def build(
    out: Path, n_complete: int, n_fix: int, n_guard: int, n_rl: int, n_student: int, n_student_guard: int, seed: int
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = Random(seed)
    index = Index((text, True) for text in load_eval_pools().texts())  # source lines are whole
    typed, typed_stats = typed_lines(index, rng)
    rng.shuffle(typed)
    # Set aside before SFT takes any line: RL prompts, then the student's own lines, which no teacher trains on.
    rl_lines, typed = typed[: 2 * n_rl], typed[2 * n_rl :]
    student_lines, typed = typed[:n_student], typed[n_student:]

    candidates = []
    for line in typed:
        if len(candidates) == n_complete:
            break
        item = complete_item(line, rng, f"train:{COMPLETE}:{len(candidates)}", "typed")
        if item is not None:
            candidates.append({"context": item.context, "target": completion_target(item.truth), "truth": item.truth})

    fixes = []
    for line in reversed(typed):  # the other end of the shuffled lines from the completion cuts
        if len(fixes) == n_fix:
            break
        item = fix_item(line, rng, f"train:{FIX}:{len(fixes)}", "typed", slip_share=SLIP_SHARE)
        if item is not None:
            fixes.append(
                training_row(FIX, item.context, item.truth if item.kind else KEEP, item.kind or "clean", "typed")
            )

    messages_, guard_pool = guard_messages(index, n_guard + n_rl // 2 + n_student_guard, rng, typed)
    guards = [training_row(GUARD, m.text, HOLD if m.hold else SEND, m.kind, "guard") for m in messages_[:n_guard]]
    prompts = rl_prompts(rl_lines, messages_[n_guard : n_guard + n_rl // 2], n_rl, rng)
    student_guard = [{"text": m.text, "hold": m.hold, "kind": m.kind} for m in messages_[n_guard + n_rl // 2 :]]
    sums = checksums()
    report = {
        "seed": seed,
        "rows": {
            "complete-candidates": _write(candidates, out / "complete-candidates.jsonl"),
            "complete-pass1": _write(
                (training_row(COMPLETE, c["context"], c["target"], "target", "typed") for c in candidates),
                out / "complete-pass1.jsonl",
            ),
            "fix": _write(fixes, out / "fix.jsonl"),
            "guard": _write(guards, out / "guard.jsonl"),
            "rl-prompts": _write(prompts, out / "rl-prompts.jsonl"),
            "student-lines": _write(({"line": line} for line in student_lines), out / "student-lines.jsonl"),
            "student-guard": _write(student_guard, out / "student-guard.jsonl"),
        },
        "typed_lines": typed_stats,
        "guard_pool": guard_pool,
        "sources": [{**asdict(SOURCES[name]), "sha256": sums.get(SOURCES[name].url)} for name in TRAIN_SOURCES],
    }
    (out / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-complete", type=int, default=40_000)
    parser.add_argument("--n-fix", type=int, default=30_000)
    parser.add_argument("--n-guard", type=int, default=15_000)
    parser.add_argument(
        "--n-rl", type=int, default=3_000, help="RL prompts per task for complete and fix; half as many for guard"
    )
    parser.add_argument("--n-student", type=int, default=120_000, help="typed lines kept for the student alone")
    parser.add_argument("--n-student-guard", type=int, default=30_000, help="guard messages kept for the student")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    report = build(
        args.out,
        args.n_complete,
        args.n_fix,
        args.n_guard,
        args.n_rl,
        args.n_student,
        args.n_student_guard,
        args.seed,
    )
    sys.stdout.write(json.dumps({k: report[k] for k in ("rows", "typed_lines", "guard_pool")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
