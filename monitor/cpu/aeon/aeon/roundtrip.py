"""Consistency check: decode real code, re-assemble each instruction from its
printed text, and require the same bytes.

This proves the printed syntax loses nothing: the disassembler's text carries
every bit the assembler needs. It does NOT prove the encodings are correct. The
decoder and assembler share one table, so a wrong field would round-trip
perfectly. Correctness comes from the vendor vectors (tests/test_isa.py) and
the branch-target check (`aeon.targets`).

Only `unknown` words are skipped, because there is no text to re-assemble. An
instruction the assembler rejects raises; it is never counted as a pass or
dropped.

    python -m aeon.roundtrip fw.bin --start 0x0A000 --bytes 0x4A421
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from .assembler import encode
from .decoder import decode_region


@dataclass(frozen=True)
class Mismatch:
    addr: int
    original: str  # hex
    reassembled: str  # hex
    text: str


@dataclass(frozen=True)
class RoundTrip:
    checked: int
    unknown: int
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def matched(self) -> int:
        return self.checked - len(self.mismatches)


def check_region(data: bytes, start: int, *, base: int = 0, nbytes: int | None = None) -> RoundTrip:
    checked = unknown = 0
    mismatches: list[Mismatch] = []
    for ins in decode_region(data, start, base=base, nbytes=nbytes):
        if not ins.known:
            unknown += 1
            continue
        checked += 1
        again = encode(ins.mnemonic, ins.operands, ins.addr)
        if again != ins.raw:
            mismatches.append(Mismatch(ins.addr, ins.raw.hex(), again.hex(), ins.text))
    return RoundTrip(checked, unknown, mismatches)


def main() -> None:
    ap = argparse.ArgumentParser(prog="aeon.roundtrip")
    ap.add_argument("image")
    ap.add_argument("--start", type=lambda s: int(s, 0), required=True)
    ap.add_argument("--base", type=lambda s: int(s, 0), default=0)
    ap.add_argument("--bytes", type=lambda s: int(s, 0), default=None, dest="nbytes")
    args = ap.parse_args()

    data = Path(args.image).read_bytes()
    r = check_region(data, args.start, base=args.base, nbytes=args.nbytes)
    print(
        f"re-assembled {r.matched}/{r.checked} decoded instructions to identical bytes "
        f"({r.unknown} unknown words skipped); consistency, not correctness"
    )
    for m in r.mismatches[:20]:
        print(f"  0x{m.addr:06X}: {m.original} -> {m.reassembled}   {m.text}")
    if len(r.mismatches) > 20:
        print(f"  ... {len(r.mismatches) - 20} more")


if __name__ == "__main__":
    main()
