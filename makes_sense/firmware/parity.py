"""Hold the firmware's C to the Python it ports, on the same inputs: the word list, the guard, fixes and suggestions.

    python -m makes_sense.firmware.parity --student <checkpoint> --words words.txt --count 15000 \
        --guard guard-A.json --hold-at 0.8553 --messages guard-mixed-seed1.jsonl rows-A.jsonl \
        --held-out complete-candidates.jsonl --student-lines lines.jsonl --items 300 --out parity.json

The C is built for this computer (host.py). Fixes and suggestions run through the whole keyboard: each item's
context is typed into it with no pause, then it works until it is done, and what it typed is compared with
predict.py's --mode lm decision on the model the engine runs (every weight at its packed 8-bit value). The engine
keeps keys and values as 16-bit numbers, so a decision whose margin is within that noise may differ; each
disagreement is reported with its margin.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from random import Random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from makes_sense.eval.items import Item, make_items
from makes_sense.eval.secrets import has_secret
from makes_sense.firmware.host import Desk, library
from makes_sense.student import export, hashed_guard, packed_words
from makes_sense.student.edits import edit_kind, one_edit
from makes_sense.student.predict import FIX_AT, SLIP_KIND_ODDS, SLIP_RATE, Student, choose_fix
from makes_sense.student.tune import held_out
from makes_sense.tasks import FIX, last_word

FEATURE_VISIT = ctypes.CFUNCTYPE(None, ctypes.c_uint16)


def _checked(results: Sequence[bool], mismatches: list) -> dict:
    return {"checked": len(results), "agree": sum(results), "mismatches": mismatches}


def words_parity(lib: ctypes.CDLL, words: Sequence[str], non_words: int, seed: int = 0) -> dict:
    """The C reader on the packed `words`: every listed word, then `non_words` unlisted words one edit from a
    listed one."""
    packed = packed_words.pack(words)
    if not lib.kb_words_open(packed):
        raise ValueError("the C cannot read the packed word list")
    listed = set(words)
    rng = Random(seed)
    near = set()
    for word in rng.sample(sorted(listed), min(len(listed), non_words)):
        near |= {s for s in one_edit(word) if s not in listed and len(s) <= packed_words.MAX_WORD}
    asked = [(w, True) for w in words] + [(w, False) for w in rng.sample(sorted(near), min(len(near), non_words))]
    answers = [lib.kb_words_has(w.encode(), len(w)) == want for w, want in asked]
    wrong = [w for (w, _), right in zip(asked, answers, strict=True) if not right]
    return {"packed_bytes": len(packed), "listed": len(words), **_checked(answers, wrong[:20])}


def c_features(lib: ctypes.CDLL, text: str) -> list[int]:
    found: list[int] = []
    visit = FEATURE_VISIT(found.append)
    data = text.encode()
    lib.kb_guard_features(data, len(data), visit)
    return found


def guard_parity(lib: ctypes.CDLL, model: dict, hold_at: float, messages: Sequence[str]) -> dict:
    """The hashed classifier (buckets exactly, scores), the secret scanner and the hold decision on `messages`."""
    packed = hashed_guard.pack(model, hold_at)
    if not lib.kb_guard_open(packed):
        raise ValueError("the C cannot read the packed guard")
    lib.kb_guard_features.argtypes = [ctypes.c_char_p, ctypes.c_uint16, FEATURE_VISIT]
    features, secrets, holds, score_gap = [], [], [], 0.0
    for text in messages:
        data = text.encode()
        features.append(c_features(lib, text) == hashed_guard.features(text))
        score = hashed_guard.hold_score(model, text)
        score_gap = max(score_gap, abs(lib.kb_guard_score(data, len(data)) - score))
        secret = has_secret(text)
        secrets.append(lib.kb_has_secret(data, len(data)) == secret)
        holds.append(lib.kb_guard_holds(data, len(data)) == (secret or score >= hold_at))
    return {
        "features": _checked(features, [m for m, ok in zip(messages, features, strict=True) if not ok][:10]),
        "largest_score_gap": score_gap,
        "secrets": _checked(secrets, [m for m, ok in zip(messages, secrets, strict=True) if not ok][:10]),
        "holds": _checked(holds, [m for m, ok in zip(messages, holds, strict=True) if not ok][:10]),
    }


def runnable_student(model: torch.nn.Module, tokenizer, folder: Path) -> bytes:
    """Pack `model` for the engine, and save it as the engine runs it (each weight at its packed value) to
    `folder` with `tokenizer`, for predict.Student. Changes `model`'s weights in place."""
    parts = export.quantized(model)
    packed = export.pack(model, parts)
    export.apply_quantized(model, parts)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return packed


def _typed(desk: Desk, context: str, pause_ms: int) -> None:
    desk.type(context, settle=False)
    desk.settle(pause_ms)


def fix_margin(typed: str, candidates: Sequence[str], logps: Sequence[float]) -> float:
    """How far choose_fix's decision is from flipping, in nats: the smaller of the best candidate's log-odds from
    FIX_AT and the gap between the two best scores."""
    total = sum(SLIP_KIND_ODDS.values())
    scores = [logps[0] + math.log1p(-SLIP_RATE)] + [
        logp + math.log(SLIP_RATE * SLIP_KIND_ODDS[edit_kind(word, typed.lower())] / total)
        for word, logp in zip(candidates, logps[1:], strict=True)
    ]
    ranked = sorted(scores, reverse=True)
    top = ranked[0]
    share = 1 / sum(math.exp(s - top) for s in scores)
    odds = math.log(share / (1 - share)) if share < 1 else math.inf
    return min(abs(odds - math.log(FIX_AT / (1 - FIX_AT))), ranked[0] - ranked[1])


def fix_parity(lib: ctypes.CDLL, student: Student, packed: tuple[bytes, bytes, bytes], items: Sequence[Item]) -> dict:
    """The keyboard's fix of each item's last word against fix_candidates and choose_fix."""
    results, mismatches, fixes = [], [], 0
    for item in items:
        typed = last_word(item.context)
        found = student.fix_candidates(item.context, min_letters=student.rules.min_fix_letters)
        want = typed if found is None else choose_fix(typed, *found)
        desk = Desk(lib, *packed)
        _typed(desk, item.context, 0)
        got = last_word(desk.text)
        right = got == want and desk.text == item.context[: len(item.context) - len(typed) - 1] + want + " "
        results.append(right)
        fixes += want != typed
        if not right:
            margin = fix_margin(typed, *found) if found else math.inf
            mismatches.append({"context": item.context, "python": want, "c": got, "margin_nats": margin})
    return {"python_fixes": fixes, **_checked(results, mismatches)}


def completion_parity(
    lib: ctypes.CDLL, student: Student, packed: tuple[bytes, bytes, bytes], items: Sequence[Item]
) -> dict:
    """The keyboard's suggestion after a pause against rollout and choose_completion, on the line as the keyboard
    leaves it (a context ending in a word and a space has that word fixed first, as on the keyboard)."""
    results, mismatches, offers = [], [], 0
    for item in items:
        context = item.context
        if context.endswith(" ") and context[-2:-1] not in ("", " "):
            context = context[: len(context) - len(last_word(context)) - 1] + student.fix_lm(context) + " "
        steps = student.rollout(context, listed_words=student.rules.listed_words)
        want = student.complete_lm(context)
        desk = Desk(lib, *packed)
        _typed(desk, item.context, 1000)
        got = desk.selected or None
        right = got == want and desk.text == context + (got or "")
        results.append(right)
        offers += want is not None
        if not right:
            mismatches.append({"context": context, "python": want, "c": got, "rollout": steps})
    return {"python_offers": offers, **_checked(results, mismatches)}


def _messages(paths: Sequence[Path]) -> list[str]:
    out = []
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out.append(row.get("context", row.get("text")))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True, help="words.txt, most frequent first")
    parser.add_argument("--count", type=int, required=True, help="the most frequent words the keyboard holds")
    parser.add_argument("--guard", type=Path, required=True, help="the trained classifier (hashed_guard.py)")
    parser.add_argument("--hold-at", type=float, required=True)
    parser.add_argument("--messages", type=Path, nargs="+", required=True, help="jsonl with `context` or `text`")
    parser.add_argument("--held-out", type=Path, required=True, help="the teacher's complete-candidates.jsonl")
    parser.add_argument("--student-lines", type=Path, required=True)
    parser.add_argument("--items", type=int, default=300, help="fix items and completion items each")
    parser.add_argument("--non-words", type=int, default=5000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    words = args.words.read_text().split()[: args.count]
    guard = json.loads(args.guard.read_text())
    with tempfile.TemporaryDirectory() as scratch:
        lib = library(Path(scratch), "model")
        report = {
            "words": words_parity(lib, words, args.non_words),
            "guard": guard_parity(lib, guard, args.hold_at, _messages(args.messages)),
        }
        checkpoint = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).eval()
        tokenizer = AutoTokenizer.from_pretrained(args.student)
        model = runnable_student(checkpoint, tokenizer, Path(scratch) / "student")
        student = Student(Path(scratch) / "student", set(words))
        packed = (model, packed_words.pack(words), hashed_guard.pack(guard, args.hold_at))
        complete, lines, _ = held_out(args.held_out, args.student_lines)
        fixes = make_items(lines, FIX, args.items, 1, "held-out")
        report["fix"] = fix_parity(lib, student, packed, fixes)
        report["complete"] = completion_parity(lib, student, packed, complete[: args.items])
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        name: {k: v for k, v in part.items() if k != "mismatches"} if "checked" in part else part
        for name, part in report.items()
    }
    sys.stdout.write(json.dumps(summary, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
