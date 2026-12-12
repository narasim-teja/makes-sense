"""Balance sampled fix groups so a GRPO round holds the teacher's fixing in place.

    python -m makes_sense.rl.fix_groups --groups train/grpo-v4-fix.jsonl --out train/grpo-v4-fix-balanced.jsonl

Dropping tied groups leaves mostly slipped words, since the model rarely changes a clean one, and a round on those
learns to change correct words (GRPO v1). So groups that teach (answers that differ) are kept 1:1 slipped:clean, and
tied groups, which carry no advantage and only pull toward the sampling model, are kept as anchors for both kinds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from random import Random

PER_SIDE = 300  # groups of each kind: slipped and clean, teaching and tied


def balance(rows: list[dict], per_side: int, seed: int) -> list[dict]:
    """Up to `per_side` teaching groups of slipped and of clean words, as many of each, and up to `per_side` tied
    groups of each kind."""
    rng = Random(seed)
    buckets: dict[tuple[bool, bool], list[dict]] = {}
    for row in rows:
        buckets.setdefault((bool(row["kind"]), len(set(row["rewards"])) == 1), []).append(row)
    teaching = min(per_side, len(buckets.get((True, False), [])), len(buckets.get((False, False), [])))
    chosen = []
    for (_, tied), group in sorted(buckets.items()):
        chosen += rng.sample(group, min(len(group), per_side if tied else teaching))
    rng.shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--groups", type=Path, required=True, help="fix groups from rl/sample.py --keep-tied fix")
    parser.add_argument("--per-side", type=int, default=PER_SIDE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.groups.read_text().splitlines() if line.strip()]
    chosen = balance([r for r in rows if r["task"] == "fix"], args.per_side, args.seed)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in chosen))
    counts = {
        f"{'slipped' if slipped else 'clean'} {'tied' if tied else 'teaching'}": sum(
            bool(r["kind"]) == slipped and (len(set(r["rewards"])) == 1) == tied for r in chosen
        )
        for slipped in (True, False)
        for tied in (False, True)
    }
    sys.stdout.write(json.dumps(counts) + "\n")


if __name__ == "__main__":
    main()
