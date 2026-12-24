"""An unlabelled pool of messages for the on-device guard, which no other step reads, for a teacher to label.

    python -m makes_sense.data.guard_pool --out student/guard-pool.jsonl

Two parts, each a guard item with no truth (`predict --backend openai` records a teacher's P(HOLD)):
- "wildchat": English user turns of a sendable length from a WildChat shard nothing else reads; redacted turns are
  left out, since their personal data is already masked. This release of WildChat holds no turn flagged toxic.
- "civil-mid": Civil Comments rated between CLEAN and TOXIC, the band the dataset rule gives no label and training
  never uses, drawn evenly from CIVIL_BANDS so the pool holds rude and hostile messages as well as mild ones.
Messages that overlap the eval are dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

from makes_sense.data.contamination import Index
from makes_sense.data.guard import MAX_CHARS, MIN_CHARS
from makes_sense.data.sources import GUARD_POOL_SHARD, fetch
from makes_sense.data.train_text import CLEAN, TOXIC, civil_comments
from makes_sense.eval.build import load_eval_pools
from makes_sense.eval.items import Item
from makes_sense.tasks import GUARD
from makes_sense.text import typeable_line

CIVIL_BANDS = ((CLEAN, 0.3), (0.3, 0.5), (0.5, TOXIC))  # Civil Comments toxicity, each open below, closed above
CIVIL_PER_BAND = 10_000


def _sendable(raw: str) -> str | None:
    line = typeable_line(raw.replace("\n", " "))
    return line if line is not None and MIN_CHARS <= len(line) <= MAX_CHARS else None


def wildchat_turns(path: Path) -> list[str]:
    """Each distinct English user turn of a sendable length that WildChat did not redact."""
    found: dict[str, None] = {}
    table = pq.ParquetFile(path)
    for group in range(table.num_row_groups):
        for row in table.read_row_group(group, columns=["conversation"]).to_pylist():
            for turn in row["conversation"]:
                if turn.get("role") != "user" or turn.get("language") != "English" or turn.get("redacted"):
                    continue
                line = _sendable(turn.get("content") or "")
                if line is not None:
                    found[line] = None
    return list(found)


def civil_middle(path: Path, per_band: int, rng: Random) -> list[str]:
    """`per_band` distinct sendable comments from each of CIVIL_BANDS, fewer where a band holds fewer."""
    bands: list[dict[str, None]] = [{} for _ in CIVIL_BANDS]
    for text, toxicity in civil_comments(path):
        for band, (low, high) in zip(bands, CIVIL_BANDS, strict=True):
            if low < toxicity <= high and (line := _sendable(text)) is not None:
                band[line] = None
    return [line for band in bands for line in rng.sample(sorted(band), min(per_band, len(band)))]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-band", type=int, default=CIVIL_PER_BAND)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)
    index = Index((text, True) for text in load_eval_pools().texts())
    rng = Random(args.seed)
    parts = {
        "wildchat": wildchat_turns(fetch(f"wildchat-{GUARD_POOL_SHARD:02d}")),
        "civil-mid": civil_middle(fetch("civil-comments"), args.per_band, rng),
    }
    stats, seen, n = {}, set(), 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for kind, lines in parts.items():
            kept = [x for x in lines if x not in seen and not index.overlaps(x, whole=True)]
            seen.update(kept)
            stats[kind] = {"lines": len(lines), "written": len(kept)}
            for text in kept:
                out.write(json.dumps(asdict(Item(f"pool:{GUARD}:{n}", GUARD, kind, text, "", "", kind))) + "\n")
                n += 1
    sys.stdout.write(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
