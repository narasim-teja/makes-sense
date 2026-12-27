"""Check a decoding against the code itself: pc-relative targets must land on
instruction boundaries.

Walk a code region linearly and collect every instruction start. A correct
decoder makes each in-region branch, jump and call target one of those
starts. A wrong decoder hits one only by chance: about one in three, since
instructions average about three bytes. Nothing here depends on the
assembler, so a shared mistake in encoder and decoder cannot pass.

`Reading` describes how a displacement is interpreted. The decoder's reading
is bytes from the instruction's own address; the other readings exist so a
test can show they fail, which proves the check can tell them apart.

    python -m aeon.targets fw.bin --start 0x0A000 --bytes 0x4A421
"""

import argparse
import collections
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .decoder import Instruction, decode_region


@dataclass(frozen=True)
class Reading:
    """Displacement in units of `unit` bytes, counted from the instruction's
    own address (`from_next=False`) or from the next instruction's."""

    unit: int = 1
    from_next: bool = False

    def target(self, ins: Instruction, decoded: int) -> int:
        disp = decoded - ins.addr  # the decoder's byte displacement
        return (ins.addr + ins.length if self.from_next else ins.addr) + disp * self.unit


DECODER = Reading()


@dataclass(frozen=True)
class Miss:
    addr: int
    target: int
    text: str


@dataclass(frozen=True)
class TargetReport:
    checked: int  # in-region targets
    hits: int
    outside: int  # targets outside the region (not checkable here)
    misses: list[Miss] = field(default_factory=list)
    by_mnemonic: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> (hits, checked)

    @property
    def rate(self) -> float:
        return self.hits / self.checked if self.checked else 0.0


def check_targets(
    instructions: Iterable[Instruction], lo: int, hi: int, reading: Reading = DECODER
) -> TargetReport:
    """Score every pc-relative target in [lo, hi) against instruction starts."""
    listing = list(instructions)
    starts = {i.addr for i in listing}
    hits = checked = outside = 0
    misses: list[Miss] = []
    per: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for ins in listing:
        for decoded in ins.targets:
            t = reading.target(ins, decoded)
            if not lo <= t < hi:
                outside += 1
                continue
            checked += 1
            per[ins.mnemonic][1] += 1
            if t in starts:
                hits += 1
                per[ins.mnemonic][0] += 1
            else:
                misses.append(Miss(ins.addr, t, ins.text))
    by = {k: (h, n) for k, (h, n) in sorted(per.items())}
    return TargetReport(checked, hits, outside, misses, by)


def check_image(
    data: bytes, start: int, nbytes: int, *, base: int = 0, reading: Reading = DECODER
) -> TargetReport:
    listing = decode_region(data, start, base=base, nbytes=nbytes)
    return check_targets(listing, base + start, base + start + nbytes, reading)


def main() -> None:
    ap = argparse.ArgumentParser(prog="aeon.targets", description=__doc__.splitlines()[0])
    ap.add_argument("image")
    ap.add_argument("--start", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--bytes", type=lambda s: int(s, 0), required=True, dest="nbytes")
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0)
    args = ap.parse_args()
    data = Path(args.image).read_bytes()
    for name, reading in [
        ("decoder (bytes, from instruction)", DECODER),
        ("halfwords, from instruction", Reading(unit=2)),
        ("bytes, from next instruction", Reading(from_next=True)),
    ]:
        r = check_image(data, args.start, args.nbytes, base=args.base, reading=reading)
        print(f"{name:36} {r.hits}/{r.checked} ({100 * r.rate:.2f}%)  [{r.outside} outside]")
    r = check_image(data, args.start, args.nbytes, base=args.base)
    for name, (h, n) in r.by_mnemonic.items():
        print(f"  {name:12} {h}/{n}")
    for m in r.misses[:20]:
        print(f"  miss 0x{m.addr:06X} -> 0x{m.target:06X}  {m.text}")


if __name__ == "__main__":
    main()
