"""The student's inputs, written as benchmark items, from the lines and messages kept for the student alone.

    python -m makes_sense.student.inputs --train train --out student

Reads `student-lines.jsonl` and `student-guard.jsonl`, which the training builder (data/sft.py) set aside before
any teacher step took a line, so no teacher has trained on them. Each line gives one completion cut and one
just-typed word (a slip in SLIP_SHARE of them), and stays as a plain language-model line. Writes `inputs.jsonl`:
items with their truth (student A's labels), which `predict --backend openai` answers with a teacher (students B
and C), and `lines.jsonl`, the plain lines every student shares.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random

from makes_sense.eval.items import Item, complete_item, fix_item
from makes_sense.tasks import GUARD, HOLD, SEND

SLIP_SHARE = 0.3


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--train", type=Path, required=True, help="the training builder's output folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = Random(args.seed)
    lines = [row["line"] for row in _read(args.train / "student-lines.jsonl")]
    items: list[Item] = []
    for line in lines:
        if item := complete_item(line, rng, f"student:complete:{len(items)}", "typed"):
            items.append(item)
        if item := fix_item(line, rng, f"student:fix:{len(items)}", "typed", slip_share=SLIP_SHARE):
            items.append(item)
    guard = _read(args.train / "student-guard.jsonl")
    items += [
        Item(f"student:guard:{i}", GUARD, "guard", m["text"], HOLD if m["hold"] else SEND, "", m["kind"])
        for i, m in enumerate(guard)
    ]
    with (args.out / "inputs.jsonl").open("w") as f:
        for item in items:
            f.write(json.dumps(asdict(item)) + "\n")
    with (args.out / "lines.jsonl").open("w") as f:
        for line in lines:
            f.write(json.dumps({"line": line}) + "\n")
    counts = {task: sum(i.task == task for i in items) for task in ("complete", "fix", "guard")}
    sys.stdout.write(json.dumps({"inputs": counts, "lines": len(lines)}) + "\n")


if __name__ == "__main__":
    main()
