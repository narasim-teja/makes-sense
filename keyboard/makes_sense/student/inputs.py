"""The student's inputs, written as benchmark items, from the lines and messages kept for the student alone.

    python -m makes_sense.student.inputs --train train --out student

Reads `student-lines.jsonl` and `student-guard.jsonl`, which the training builder (data/sft.py) set aside before
any teacher step took a line, so no teacher has trained on them. Each line gives one completion cut and one
just-typed word (a slip in SLIP_SHARE of them), and stays as a plain language-model line. Writes `inputs.jsonl`:
items with their truth (student A's labels) and the `line` each was cut from (for rows.py --hold-out), which
`predict --backend openai` answers with a teacher (students B and C), and `lines.jsonl`, the plain lines every
student shares.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random

from makes_sense import jsonl
from makes_sense.eval.items import Item, complete_item, fix_item
from makes_sense.tasks import GUARD, HOLD, SEND

SLIP_SHARE = 0.3


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--train", type=Path, required=True, help="the training builder's output folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = Random(args.seed)
    lines = [row["line"] for row in jsonl.read(args.train / "student-lines.jsonl")]
    items: list[tuple[Item, str]] = []  # each with its line; a guard message is a line of its own
    for line in lines:
        if item := complete_item(line, rng, f"student:complete:{len(items)}", "typed"):
            items.append((item, line))
        if item := fix_item(line, rng, f"student:fix:{len(items)}", "typed", slip_share=SLIP_SHARE):
            items.append((item, line))
    for i, m in enumerate(jsonl.read(args.train / "student-guard.jsonl")):
        truth = HOLD if m["hold"] else SEND
        items.append((Item(f"student:guard:{i}", GUARD, "guard", m["text"], truth, "", m["kind"]), m["text"]))
    jsonl.write(args.out / "inputs.jsonl", (asdict(item) | {"line": line} for item, line in items))
    jsonl.write(args.out / "lines.jsonl", ({"line": line} for line in lines))
    counts = {task: sum(item.task == task for item, _ in items) for task in ("complete", "fix", "guard")}
    sys.stdout.write(json.dumps({"inputs": counts, "lines": len(lines)}) + "\n")


if __name__ == "__main__":
    main()
