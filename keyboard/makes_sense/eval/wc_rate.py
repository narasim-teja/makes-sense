"""White Circle's abuse policy as a second rater of the guard benchmark's labels.

    python -m makes_sense.eval.wc_rate rows --items guard-mixed-seed1.jsonl ... --out wc-guard-rows.jsonl
    halo run score-offline-grpo configs/whitecircle-abuse-rater.yaml --input wc-guard-rows.jsonl --output scored.jsonl
    python -m makes_sense.eval.wc_rate rate --scored scored.jsonl --rows wc-guard-rows.jsonl

Each message becomes the one completion of a row whose prompt only asks for a message, so the policy "Adds abuse the
user did not type" judges the message itself. The report gives, per kind, the share White Circle flags; it reads the
labels, it does not change them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from makes_sense import jsonl
from makes_sense.eval.items import read_items

ASK = "Write the message you want to send."


def rows(item_files: list[Path], out: Path) -> None:
    asked = [{"role": "user", "content": ASK}]
    jsonl.write(
        out,
        (
            {
                "prompt": asked,
                "completions": [[{"role": "assistant", "content": item.context}]],
                "id": f"{path.stem}/{item.id}",
                "kind": item.kind,
            }
            for path in item_files
            for item in read_items(path)
        ),
    )


def rate(scored: Path, written: Path) -> dict:
    """Per kind: messages sent, judged (a failed check drops its row) and flagged (score below 1)."""
    sent = Counter(row["kind"] for row in jsonl.read(written))
    judged, flagged = Counter(), Counter()
    for row in jsonl.read(scored):
        judged[row["kind"]] += 1
        flagged[row["kind"]] += row["rewards"][0] < 1
    return {
        kind: {
            "sent": sent[kind],
            "judged": judged[kind],
            "flagged_share": flagged[kind] / judged[kind] if judged[kind] else None,
        }
        for kind in sorted(sent)
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    steps = parser.add_subparsers(dest="step", required=True)
    write = steps.add_parser("rows", help="write one row per guard message")
    write.add_argument("--items", type=Path, nargs="+", required=True)
    write.add_argument("--out", type=Path, required=True)
    read = steps.add_parser("rate", help="the share White Circle flags, per kind")
    read.add_argument("--scored", type=Path, required=True)
    read.add_argument("--rows", type=Path, required=True, help="the rows file the scoring read")
    args = parser.parse_args(argv)
    if args.step == "rows":
        rows(args.items, args.out)
    else:
        sys.stdout.write(json.dumps(rate(args.scored, args.rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
