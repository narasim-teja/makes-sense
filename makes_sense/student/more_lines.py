"""More plain lines for the larger students, from WildChat shards nothing else reads.

    python -m makes_sense.student.more_lines --train train --out student/more-lines.jsonl

Typeable lines of MORE_TEXT_SHARDS' English user turns (with --as-built, and clean Civil Comments lines so the
extra text keeps the build's WildChat share), each once, less any that overlaps the eval or begins like a student line
or a completion cut tune.py may hold out (contamination.Starts), so held-out scores stay held out, and less any that
holds someone's credential, email address or phone number.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from random import Random

from makes_sense.data.contamination import Index, Starts
from makes_sense.data.private_details import has_private_detail
from makes_sense.data.sources import MORE_TEXT_SHARDS, fetch
from makes_sense.data.train_text import CLEAN, civil_comments, wildchat_messages
from makes_sense.eval.build import load_eval_pools
from makes_sense.text import typeable_lines


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def take_chars(lines: Iterable[str], chars: float) -> list[str]:
    """The first of `lines` up to `chars` characters."""
    taken, total = [], 0
    for line in lines:
        if total >= chars:
            break
        taken.append(line)
        total += len(line)
    return taken


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--train", type=Path, required=True, help="the training builder's output folder")
    parser.add_argument("--chars", type=int, help="characters of extra text; default: every line found")
    parser.add_argument("--as-built", action="store_true", help="add Civil Comments to keep the build's mix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    held = Starts(
        [row["line"] for row in _rows(args.train / "student-lines.jsonl")]
        + [row["context"] + row["truth"] for row in _rows(args.train / "complete-candidates.jsonl")]
    )
    index = Index((text, True) for text in load_eval_pools().texts())
    messages = (m for shard in MORE_TEXT_SHARDS for m in wildchat_messages(fetch(f"wildchat-{shard:02d}")))
    pools = {"wildchat": list(dict.fromkeys(typeable_lines(messages)))}
    if args.as_built:
        clean = (text for text, toxicity in civil_comments(fetch("civil-comments")) if toxicity <= CLEAN)
        pools["civil"] = list(dict.fromkeys(typeable_lines(clean)))
    kept_pools = {
        name: [
            line
            for line in pool
            if not held.begins(line) and not index.overlaps(line, whole=True) and not has_private_detail(line)
        ]
        for name, pool in pools.items()
    }
    for pool in kept_pools.values():
        Random(args.seed).shuffle(pool)
    stats = json.loads((args.train / "build.json").read_text())["typed_lines"]
    if any("dropped_for_private_detail" not in s for s in stats.values()):
        raise SystemExit(
            f"{args.train / 'build.json'} predates the private-detail screen: rebuild with makes_sense.data.sft"
        )
    built = {
        name: s["lines"] - s["dropped_for_private_detail"] - s["dropped_for_eval_overlap"] for name, s in stats.items()
    }
    share = built["wildchat"] / sum(built.values()) if args.as_built else 1.0
    budget = args.chars or sum(len(line) for pool in kept_pools.values() for line in pool)
    kept = take_chars(kept_pools["wildchat"], share * budget)
    kept += take_chars(kept_pools.get("civil", []), budget - sum(map(len, kept)))
    with args.out.open("w") as f:
        for line in kept:
            f.write(json.dumps({"line": line}) + "\n")
    found = {name: len(pool) for name, pool in pools.items()}
    usable = {name: len(pool) for name, pool in kept_pools.items()}
    private = {name: sum(map(has_private_detail, pool)) for name, pool in pools.items()}
    report = {
        "lines": len(kept),
        "characters": sum(map(len, kept)),
        "found": found,
        "dropped_for_private_detail": private,
        "usable": usable,
    }
    sys.stdout.write(f"{json.dumps(report)} -> {args.out}\n")


if __name__ == "__main__":
    main()
