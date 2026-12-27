"""Recover the 32-bit constants the firmware builds, to map memory.

AEON, like OpenRISC, builds a 32-bit constant in steps. A `movhi` sets the
high half, then `ori`/`addi` add the low half. This module reports every
`ori`/`addi` result whose source register holds such a movhi-built ("wide")
value, as tracked by `aeon.values` inside basic blocks.

What this measures is which constants the code builds. A constant is not
proof that memory exists there, or how much. Which addresses are what is the
chip's business, so the regions to count them by are given with `--region`:

    python -m aeon.memmap fw.bin --start 0x0A000 --bytes 0x4A421 \
        --region 0xA0000000:0xB0000000:registers --region 0xB0000000:0xB0010000:RAM
"""

import argparse
import collections
import operator
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .decoder import Instruction, decode_region
from .values import MASK, Const, propagate


@dataclass(frozen=True)
class LowHalf:
    source: str  # operand letter of the register holding the high half
    imm: str  # operand letter of the low half
    combine: Callable[[int, int], int]
    via: str


LOW_HALF = {
    "bg.ori": LowHalf("A", "u", operator.or_, "movhi+ori"),
    "bn.ori": LowHalf("A", "u", operator.or_, "movhi+ori"),
    "bg.addi": LowHalf("A", "s", operator.add, "movhi+addi"),
    "bn.addi": LowHalf("A", "s", operator.add, "movhi+addi"),
    "bt.addi": LowHalf("D", "s", operator.add, "movhi+addi"),
}


@dataclass(frozen=True)
class Region:
    start: int
    stop: int
    name: str

    @classmethod
    def parse(cls, text: str) -> "Region":
        """START:STOP:NAME, as the command line gives it."""
        start, stop, name = text.split(":", 2)
        return cls(int(start, 0), int(stop, 0), name)


def region_of(addr: int, regions: Iterable[Region]) -> str:
    return next((r.name for r in regions if r.start <= addr < r.stop), "other")


@dataclass(frozen=True)
class Pointer:
    at: int  # address of the instruction that completed the constant
    value: int  # the 32-bit constant built
    via: str


def pair_constants(listing: Iterable[Instruction]) -> Iterator[Pointer]:
    """Yield each constant an ori/addi builds on a movhi-built register."""
    for ins, regs in propagate(listing):
        low = LOW_HALF.get(ins.mnemonic)
        if low is None:
            continue
        src = regs.get(ins.values[low.source])
        if isinstance(src, Const) and src.wide:
            yield Pointer(ins.addr, low.combine(src.value, ins.values[low.imm]) & MASK, low.via)


def recover_pointers(data: bytes, start: int, *, base: int = 0, nbytes: int | None = None):
    return pair_constants(decode_region(data, start, base=base, nbytes=nbytes))


def main() -> None:
    ap = argparse.ArgumentParser(prog="aeon.memmap", description="recover built constants")
    ap.add_argument("image")
    ap.add_argument("--start", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0)
    ap.add_argument("--bytes", type=lambda s: int(s, 0), default=None, dest="nbytes")
    ap.add_argument("--samples", type=int, default=4, help="example values per region")
    ap.add_argument(
        "--region",
        type=Region.parse,
        action="append",
        default=[],
        dest="regions",
        metavar="START:STOP:NAME",
        help="count the constants in it apart (may be given again)",
    )
    args = ap.parse_args()

    data = Path(args.image).read_bytes()
    pointers = list(recover_pointers(data, args.start, base=args.base, nbytes=args.nbytes))
    by_region: dict[str, list[int]] = collections.defaultdict(list)
    for p in pointers:
        by_region[region_of(p.value, args.regions)].append(p.value)

    print(f"recovered {len(pointers)} built constants\n")
    for name in [r.name for r in args.regions] + ["other"]:
        vals = by_region.get(name)
        if not vals:
            continue
        examples = sorted(set(vals))[: args.samples]
        print(f"{name:16} {len(vals):5d} refs  range 0x{min(vals):08X}-0x{max(vals):08X}")
        print("    e.g. " + ", ".join(f"0x{a:08X}" for a in examples))


if __name__ == "__main__":
    main()
