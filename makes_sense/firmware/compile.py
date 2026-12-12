"""From a board to its firmware: pick the student size the board holds, train it, then build it into the firmware.

    python -m makes_sense.firmware.compile plan --board <folder> --s0 student.bin --words words.txt --guard guard.bin
    python -m makes_sense.firmware.compile finish --board <folder> --checkpoint <trained student> \
        --words words.txt --guard guard.bin

`plan` builds the board once with an S0 student (any S0: the bytes do not depend on the weights), sizes every
student against that build (sizing.py), and prints the training command for the largest size that fits (hf_jobs.py).
Training costs money and takes a while, so `plan` only prints it. `finish` packs the trained student and builds and
fit-checks the board's firmware with it. A board nobody has timed gets no size unless --by-memory picks the largest
that fits its memory; a size wider than MKS1 can pack (S2 and up) stops at the exporter's error.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import tempfile
import tomllib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from makes_sense.firmware import build, sizing
from makes_sense.student import export
from makes_sense.student.training import HOLD_OUT, RECIPES, WARMUP_STEPS


def choose(verdicts: list[sizing.Verdict], by_memory: bool) -> str | None:
    """The largest size with no miss; with `by_memory`, the largest whose only miss is that nobody timed the board."""
    allowed = {sizing.UNTIMED} if by_memory else set()
    fitting = [v.size for v in verdicts if set(v.misses) <= allowed]
    return fitting[-1] if fitting else None


def train_command(size: str, dataset: str, bucket: str) -> list[str]:
    """The hf_jobs.py command that trains a `size` student with the size curve's recipe."""
    steps, rate = RECIPES[size]
    overrides = f"--max_steps={steps} --learning_rate={rate} --warmup_steps={WARMUP_STEPS}"
    return [
        "python", "-m", "makes_sense.hf_jobs", "submit", "--dataset", dataset, "--bucket", bucket,
        "--tag", f"LM-board-{size}", "--size", size, "--windows", "--hold-out", str(HOLD_OUT),
        "--overrides", overrides,
    ]  # fmt: skip


def plan(args: argparse.Namespace) -> None:
    fit = build.build(args.board, args.s0, args.words, args.guard)
    device = tomllib.loads((sizing.BOARDS / args.board / "device.toml").read_text())
    verdicts = sizing.judge(device, fit)
    for v in verdicts:
        sys.stdout.write(f"{v.size}: flash {v.flash_bytes:,}, RAM {v.ram_bytes:,}; {'; '.join(v.misses) or 'fits'}\n")
    size = choose(verdicts, args.by_memory)
    if size is None:
        raise SystemExit(f"{args.board}: no student size fits" + ("" if args.by_memory else " (see --by-memory)"))
    sys.stdout.write(
        f"\n{args.board} takes {size}. Train it with:\n  {shlex.join(train_command(size, args.dataset, args.bucket))}\n"
    )


def finish(args: argparse.Namespace) -> None:
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32).eval()
    with tempfile.TemporaryDirectory() as scratch:
        packed = Path(scratch, "student.bin")
        try:
            packed.write_bytes(export.pack(model, export.quantized(model)))
        except ValueError as refused:  # a size wider than MKS1 holds
            raise SystemExit(f"{args.board}: {refused}") from None
        report = build.build(args.board, packed, args.words, args.guard)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["fits"]:
        raise SystemExit(f"{args.board}: the firmware with this student does not fit")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    steps = parser.add_subparsers(dest="step", required=True)
    first = steps.add_parser("plan", help="size the board and print the training command")
    first.add_argument("--s0", type=Path, required=True, help="any packed S0 student (student/export.py --out)")
    first.add_argument("--by-memory", action="store_true", help="for a board nobody has timed")
    first.add_argument("--dataset", default="<user>/makes-sense-train")
    first.add_argument("--bucket", default="<user>/halo-runs")
    last = steps.add_parser("finish", help="pack the trained student and build the firmware with it")
    last.add_argument("--checkpoint", type=Path, required=True, help="the trained student's checkpoint folder")
    for step in (first, last):
        step.add_argument("--board", required=True, help="a folder of firmware/boards")
        step.add_argument("--words", type=Path, required=True)
        step.add_argument("--guard", type=Path, required=True)
    args = parser.parse_args(argv)
    (plan if args.step == "plan" else finish)(args)


if __name__ == "__main__":
    main()
