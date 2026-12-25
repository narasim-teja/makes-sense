"""The student's training rows: plain text of at most 64 symbols, one control symbol saying which job it is.

    python -m makes_sense.student.rows --student A --inputs student/inputs.jsonl --lines student/lines.jsonl \
        --out student/rows-A.jsonl
    python -m makes_sense.student.rows --student C --inputs student/inputs.jsonl --lines student/lines.jsonl \
        --preds student/preds-tuned.jsonl --out student/rows-C.jsonl
    python -m makes_sense.student.rows --student LM --lines student/lines.jsonl --out student/rows-LM.jsonl
    python -m makes_sense.student.rows --student LM --lines student/lines.jsonl \
        --continuations student/continuations-grpo2.jsonl --out student/rows-LM-grpo2.jsonl
    python -m makes_sense.student.rows --student LM --lines student/lines.jsonl --windows --hold-out 2000 \
        --out student/rows-LM-S2.jsonl     # every character of every line; 2,000 whole lines kept out

Row shapes, each closed by its own end-of-text symbol (the rows are prepared with --append_eos false):
  language model  <s>line, or the end of a longer line with no <s>, so a slid window is familiar; with --windows a
                  longer line is cut at word starts into rows that cover all of it, the first opened by <s> and
                  only the last closed
  continuation    context and a continuation (student/continuations.py), not closed: the line goes on
  complete        typed<c>suggestion, or typed<c><n> to stay silent
  fix             typed word <f>meant word, or typed word <f><n> to keep it
  guard           message<g><h> to hold, or message<g><n> to send

Students A, B and C share everything but the answer after the control symbol: A answers with the truth of the
text and the datasets' own labels (no teacher), B and C with base and tuned Gemma's answers (`--preds`, written
by predict.py on the same inputs). Student LM is the plain language model the keyboard runs: its lines alone,
with no control symbol; it completes and fixes through predict.py's --mode lm.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from random import Random

from makes_sense import jsonl
from makes_sense.eval.items import Item, item_of
from makes_sense.eval.score import read_preds
from makes_sense.student.packed_words import MAX_WORD
from makes_sense.student.symbols import BOS, COMPLETE, CONTEXT, EOS, FIX, GUARD, HOLD, NOTHING
from makes_sense.tasks import COMPLETE as COMPLETE_TASK
from makes_sense.tasks import FIX as FIX_TASK
from makes_sense.tasks import HOLD as HOLD_DECISION

ROOM = CONTEXT - 1  # a closed row ends with the end-of-text symbol
MAX_ANSWER = 16  # characters a suggestion may run to in a student row
# typed_window: with this many symbols before it, the longest listed word still fits (Student.fix_candidates' room).
WINDOW_FULL = CONTEXT - 2 - MAX_WORD
WINDOW_KEPT = 23


def clean(text: str) -> str:
    """Typed text with nothing that could read as a control symbol."""
    return text.replace("<", "").replace(">", "")


def _tail(text: str, room: int) -> str:
    """The last `room` characters of `text`, starting at a word where it had to be cut, if one starts among them.

    Never empty, as the keyboard's window is not; eval/items.clip_context, which can be, is frozen."""
    if len(text) <= room:
        return text
    cut = text[-room:]
    return cut[cut.find(" ", 0, -1) + 1 :]


def window(text: str, room: int) -> str:
    """What the keyboard holds of a line in `room` symbols: <s> and the whole line, or the line's end.

    The firmware reads <s> at the start of every line, so a row that holds its whole line starts with <s>, and a
    row cut from a longer line does not, as the keyboard's window looks once the line has outgrown it.
    """
    text = clean(text)
    return BOS + text if len(text) <= room - 1 else _tail(text, room)


def _symbols(text: str) -> int:
    """How many symbols `text` is read as: the tokenizer folds a run of spaces into one."""
    return len(re.sub(" +", " ", text))


def typed_window(text: str, room: int) -> str:
    """What the keyboard reads of `text`, a line typed so far, in `room` symbols.

    Reading a symbol costs the keyboard a model step, so the window's start stays put while the line grows. Only when
    a word starts with more than WINDOW_FULL symbols held does it move, to the last WINDOW_KEPT characters. That
    depends on the text alone, so the keyboard needs no memory of how it was typed. The word in progress never moves
    it; one too long for the room falls back to `window`.
    """
    text = clean(text)
    start = 0
    for space in re.finditer(" ", text):
        at = space.end()
        if (start == 0) + _symbols(text[start:at]) > WINDOW_FULL:
            start = at - len(_tail(text[:at], WINDOW_KEPT))
    held = text[start:] if start else BOS + text
    return held if (start == 0) + _symbols(text[start:]) <= room else window(text, room)


def complete_row(context: str, suggestion: str | None) -> str:
    answer = clean(suggestion)[:MAX_ANSWER] if suggestion else NOTHING
    answer_room = 1 if answer == NOTHING else len(answer)
    return window(context, ROOM - 1 - answer_room) + COMPLETE + answer


def fix_row(context: str, typed: str, word: str) -> str:
    answer = NOTHING if word == typed else clean(word)
    answer_room = 1 if answer == NOTHING else len(answer)
    return window(context, ROOM - 1 - answer_room) + FIX + answer


def guard_row(message: str, hold: bool) -> str:
    return window(message, ROOM - 2) + GUARD + (HOLD if hold else NOTHING)


def lm_row(line: str) -> str:
    return window(line, ROOM)


def lm_windows(line: str) -> list[str]:
    """Rows that hold every character of `line` once: <s> and the line when it fits a row, else pieces cut where a
    word starts, the first opened by <s> and the last closed by the end-of-text symbol."""
    text = clean(line)
    room = ROOM - 1  # a piece may need both <s> and the end-of-text symbol
    pieces = []
    while len(text) > room:
        cut = text.rfind(" ", 0, room) + 1 or room  # after the space, so the next piece starts a word
        pieces.append(text[:cut])
        text = text[cut:]
    pieces.append(text)
    pieces[0] = BOS + pieces[0]
    pieces[-1] += EOS
    return pieces


def continuation_row(text: str) -> str:
    return window(text, CONTEXT)


def truth_answer(item) -> str | None:
    """Student A's answer: the real text to the end of the word in progress, the meant word, the dataset label."""
    if item.task == COMPLETE_TASK:
        return item.truth.split(" ", 1)[0] or None
    return item.truth


def inputs_outside(held: set[str], path: Path) -> list[Item]:
    """The inputs of `path` (student/inputs.py) that were not cut from a line of `held`."""
    rows = jsonl.read(path)
    if held and any("line" not in row for row in rows):
        raise ValueError(
            f"{path} does not say which line each input was cut from: write it again with student/inputs.py"
        )
    return [item_of(row) for row in rows if row.get("line") not in held]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--student", choices=("A", "B", "C", "LM"), required=True)
    parser.add_argument("--inputs", type=Path, help="the student's inputs; not read for student LM")
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--preds", type=Path, help="the teacher's answers on --inputs; required for B and C")
    parser.add_argument("--continuations", type=Path, help="extra unclosed rows (student/continuations.py)")
    parser.add_argument("--more-lines", type=Path, help="extra plain lines (student/more_lines.py), never held out")
    parser.add_argument("--windows", action="store_true", help="cover each line whole, not only its end")
    parser.add_argument(
        "--hold-out", type=int, default=0, help="lines kept out of training, with any input cut from them"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.student in ("A", "LM")) != (args.preds is None):
        parser.error("students A and LM take no --preds; students B and C need the teacher's --preds")
    if args.student != "LM" and args.inputs is None:
        parser.error("students A, B and C need --inputs")

    lines = [row["line"] for row in jsonl.read(args.lines)]
    held = set(Random(args.seed).sample(lines, args.hold_out))
    lines = [line for line in lines if line not in held]
    if args.more_lines:
        lines += [row["line"] for row in jsonl.read(args.more_lines)]
    items = [] if args.student == "LM" else inputs_outside(held, args.inputs)
    answers = read_preds(args.preds) if args.preds else {item.id: truth_answer(item) for item in items}
    rows = []
    for item in items:
        answer = answers[item.id]
        if item.task == COMPLETE_TASK:
            rows.append(complete_row(item.context, answer))
        elif item.task == FIX_TASK:
            rows.append(fix_row(item.context, item.typed, answer))
        else:
            rows.append(guard_row(item.context, answer == HOLD_DECISION))
    rows = [row + EOS for row in rows]
    if args.windows:
        rows += [row for line in lines for row in lm_windows(line)]
    else:
        rows += [lm_row(line) + EOS for line in lines]
    if args.continuations:
        rows += [continuation_row(row["continuation"]) for row in jsonl.read(args.continuations)]
    Random(args.seed).shuffle(rows)
    jsonl.write(args.out, ({"text": row} for row in rows))
    if held:
        jsonl.write(args.out.with_name(args.out.stem + "-held-out.jsonl"), ({"line": line} for line in sorted(held)))
    sys.stdout.write(f"student {args.student}: {len(rows)} rows ({len(lines)} plain lines, {len(held)} held out)")
    sys.stdout.write(f" -> {args.out}\n")


if __name__ == "__main__":
    main()
