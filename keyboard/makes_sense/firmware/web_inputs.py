"""Write the web page's inputs: the packed model, word list and guard the firmware carries, and what the page says
about them.

    python -m makes_sense.firmware.web_inputs --model student.bin --words words.txt --guard guard.bin \
        --out makes_sense/web/public

The word list is packed exactly as build.py packs it for a board: the board's share of it (device.toml's `words`),
or --count words. Beside the three files in --out, --facts (by default src/generated/facts.json next to --out) holds
their sizes and SHA-256 digests, the word count, the model's shape and what was measured on the board's chip
(device.toml), so the page states nothing it was not given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

from makes_sense.firmware.build import HERE, engine_sizes, packed_word_list

CHIP_FACTS = ("name", "chip", "usable_flash_bytes", "ram_bytes", "ms_per_step", "fix_ms", "suggest_ms")


def write(model: Path, words: Path, guard: Path, count: int | None, out: Path, facts: Path, board: str) -> dict:
    device = tomllib.loads((HERE / "boards" / board / "device.toml").read_text())
    count = device["words"] if count is None else count
    files = {
        "model.bin": model.read_bytes(),
        "words.bin": packed_word_list(words, count),
        "guard.bin": guard.read_bytes(),
    }
    sizes = engine_sizes(files["model.bin"])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    report = {
        "files": {
            name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in files.items()
        },
        "words": count,
        "model": {"width": sizes["MS_MAX_WIDTH"], "layers": sizes["MS_MAX_LAYERS"], "hidden": sizes["MS_MAX_HIDDEN"]},
        "board": {"id": board, **{key: device[key] for key in CHIP_FACTS}},
    }
    facts.parent.mkdir(parents=True, exist_ok=True)
    facts.write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True, help="the packed student (student/export.py)")
    parser.add_argument("--words", type=Path, required=True, help="words.txt, most frequent first")
    parser.add_argument("--guard", type=Path, required=True, help="the packed guard (student/hashed_guard.py pack)")
    parser.add_argument("--count", type=int, help="words to pack in place of the board's own count (device.toml)")
    parser.add_argument("--out", type=Path, required=True, help="the page's public folder")
    parser.add_argument("--facts", type=Path, help="where facts.json goes (default: src/generated/ beside --out)")
    parser.add_argument(
        "--board", default="keychron_v1_ansi_encoder", help="the board whose word count and measurements to use"
    )
    args = parser.parse_args(argv)
    facts = args.facts or args.out.parent / "src" / "generated" / "facts.json"
    report = write(args.model, args.words, args.guard, args.count, args.out, facts, args.board)
    sys.stdout.write(json.dumps(report["files"], indent=2) + "\n")


if __name__ == "__main__":
    main()
