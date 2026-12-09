"""Add a White Circle score to the keystroke rewards of offline GRPO groups.

    python -m makes_sense.rl.combine --scored grpo-wc.jsonl --out grpo-final.jsonl

`halo run score-offline-grpo` rewrites a row's `rewards` with its own terms only (here: the White Circle term,
weighted in its YAML). The row's `keys_rewards` column, written by sample.py, passes through untouched, so the
final reward of each answer is its keystroke reward plus its weighted White Circle score. Run the scoring with
`on_error: neutral`, so no answer is dropped and both lists stay the same length.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, tied = 0, 0
    with args.out.open("w") as out:
        for line in args.scored.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if len(row["rewards"]) != len(row["keys_rewards"]):
                raise ValueError(
                    "an answer was dropped while scoring; run the White Circle term with on_error: neutral"
                )
            row["rewards"] = [k + w for k, w in zip(row["keys_rewards"], row["rewards"], strict=True)]
            if len(set(row["rewards"])) == 1:
                tied += 1
                continue
            out.write(json.dumps(row) + "\n")
            rows += 1
    sys.stdout.write(json.dumps({"groups": rows, "tied_dropped": tied}) + "\n")


if __name__ == "__main__":
    main()
