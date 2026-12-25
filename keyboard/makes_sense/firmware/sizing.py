"""The largest student a board can hold: each size of student/arch.SIZES against the board's flash, RAM and time.

    python -m makes_sense.firmware.sizing --board keychron_v1_ansi_encoder --fit <build.py's fit report, with S0>

Flash and RAM are exact from one real build (its packed model and engine memory swapped for each size's); time is the
board's measured S0 times scaled by multiply-adds per step, an estimate that only a run on the chip replaces.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from makes_sense.student.arch import SIZES
from makes_sense.student.export import MKS1_LARGEST
from makes_sense.student.symbols import CONTEXT, SYMBOLS

BOARDS = Path(__file__).parent / "boards"
MEAN_SEEN = CONTEXT // 2  # symbols a step attends to, on average, while a line fills the window
LINEARS = 7  # q, k, v, o, gate, up, down: model.c's tables per layer, with two norms
UNTIMED = "time per step unknown"


def packed_bytes(width: int, layers: int, hidden: int) -> int:
    """The bytes of a student in MKS1: a 16-byte header, then a 4-byte step and one byte a number per tensor."""
    per_layer = 2 * (4 + width) + 4 * (4 + width * width) + 3 * (4 + width * hidden)
    return 16 + (4 + len(SYMBOLS) * width) + layers * per_layer + (4 + width)


def engine_ram(width: int, layers: int, hidden: int) -> int:
    """model.c's working memory for a shape: the 16-bit keys and values with a float scale each, the layer tables,
    the RoPE turns and the step's float buffers."""
    cache = 2 * layers * CONTEXT * (2 * width + 4)
    tables = layers * (2 + LINEARS) * 8 + 2 * 8
    buffers = 4 * (width // 2 + 7 * width + 2 * hidden + CONTEXT)
    return cache + tables + buffers


def multiply_adds(width: int, layers: int, hidden: int, seen: int = MEAN_SEEN) -> int:
    """Multiply-adds of one model step attending to `seen` symbols: the linear layers, attention, the output."""
    return layers * (4 * width * width + 3 * width * hidden + 2 * width * seen) + len(SYMBOLS) * width


@dataclass(frozen=True)
class Verdict:
    size: str
    packed_bytes: int
    flash_bytes: int
    ram_bytes: int
    ms_per_step: float | None
    fix_ms: float | None
    suggest_ms: float | None
    misses: tuple[str, ...]


def judge(device: dict, fit: dict) -> list[Verdict]:
    """Every size against `device` (device.toml), from `fit`, one real build's report for that board."""
    width, layers, _, hidden = SIZES["S0"]
    if fit["model_bytes"] != packed_bytes(width, layers, hidden):
        raise ValueError("the fit report's build did not carry an S0 student; build the board with one first")
    flash_rest = fit["flash_bytes"] - fit["model_bytes"]
    ram_rest = fit["ram_bytes"] - engine_ram(width, layers, hidden)
    s0_macs = multiply_adds(width, layers, hidden)
    verdicts = []
    for size, (w, n, _, h) in SIZES.items():
        packed, misses = packed_bytes(w, n, h), []
        flash, ram = flash_rest + packed, ram_rest + engine_ram(w, n, h)
        if max(w, n, h) > MKS1_LARGEST:
            misses.append(f"MKS1 holds sizes up to {MKS1_LARGEST}")
        if flash > device["usable_flash_bytes"]:
            misses.append(f"flash {flash:,} > {device['usable_flash_bytes']:,}")
        if ram > device["ram_bytes"]:
            misses.append(f"RAM {ram:,} > {device['ram_bytes']:,}")
        scale = multiply_adds(w, n, h) / s0_macs
        timed = all(key in device for key in ("ms_per_step", "fix_ms", "suggest_ms"))
        step, fix, suggest = (
            (scale * device[k] for k in ("ms_per_step", "fix_ms", "suggest_ms")) if timed else (None,) * 3
        )
        if not timed:
            misses.append(UNTIMED)
        else:
            if fix > device["fix_budget_ms"]:
                misses.append(f"fix ~{fix:,.0f} ms > {device['fix_budget_ms']} ms")
            if suggest > device["suggest_budget_ms"]:
                misses.append(f"suggestion ~{suggest:,.0f} ms > {device['suggest_budget_ms']} ms")
        verdicts.append(Verdict(size, packed, flash, ram, step, fix, suggest, tuple(misses)))
    return verdicts


def choose(verdicts: list[Verdict], by_memory: bool) -> str | None:
    """The largest size with no miss; with `by_memory`, the largest whose only miss is that nobody timed the board."""
    allowed = {UNTIMED} if by_memory else set()
    fitting = [v.size for v in verdicts if set(v.misses) <= allowed]
    return fitting[-1] if fitting else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--board", default="keychron_v1_ansi_encoder")
    parser.add_argument("--fit", type=Path, required=True, help="build.py's fit report for this board, with S0")
    args = parser.parse_args(argv)
    device = tomllib.loads((BOARDS / args.board / "device.toml").read_text())
    verdicts = judge(device, json.loads(args.fit.read_text()))
    largest = choose(verdicts, by_memory=False)
    report = {
        "board": device["name"],
        "time_per_step": device.get("ms_per_step_source", "unknown"),
        "sizes": [asdict(v) for v in verdicts],
        "largest": largest,
        "largest_by_memory": choose(verdicts, by_memory=True),  # for a board nobody has timed; not a pick
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if largest is None:
        raise SystemExit(f"{args.board}: no student size fits")


if __name__ == "__main__":
    main()
