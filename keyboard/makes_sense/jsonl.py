"""JSON Lines files: one JSON object a line, the form of every item, row and prediction file here."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path


def read(path: Path) -> list[dict]:
    """The rows of `path`, in order; blank lines are skipped."""
    with path.open() as lines:
        return [json.loads(line) for line in lines if line.strip()]


def write(path: Path, rows: Iterable[dict]) -> int:
    """Write `rows` to `path`, and return how many there were."""
    count = 0
    with path.open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
            count += 1
    return count
