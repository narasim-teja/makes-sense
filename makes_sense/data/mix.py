"""Merge the labelled rows of every task into the one file Halo trains on.

    python -m makes_sense.data.mix --rows train/complete.jsonl train/fix.jsonl train/guard.jsonl --out train --seed 0

Writes `sft.jsonl` (or `<name>.jsonl`), each row only its `prompt` (what Halo reads, through `conversation_field: prompt`), in an
order fixed by `seed`, and `sft-meta.jsonl`, the task, kind and source of each row in the same order.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--rows", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="sft", help="writes <name>.jsonl and <name>-meta.jsonl")
    args = parser.parse_args(argv)
    rows = [json.loads(line) for path in args.rows for line in path.read_text().splitlines() if line.strip()]
    Random(args.seed).shuffle(rows)
    with (args.out / f"{args.name}.jsonl").open("w") as sft, (args.out / f"{args.name}-meta.jsonl").open("w") as meta:
        for row in rows:
            sft.write(json.dumps({"prompt": row["prompt"]}) + "\n")
            meta.write(json.dumps({k: row[k] for k in ("task", "kind", "source")}) + "\n")
    counts = Counter((row["task"], row["kind"]) for row in rows)
    sys.stdout.write(
        json.dumps({"rows": len(rows), "by_task_kind": {f"{t}/{k}": n for (t, k), n in counts.items()}}) + "\n"
    )


if __name__ == "__main__":
    main()
