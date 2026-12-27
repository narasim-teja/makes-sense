"""Command line: disassemble a region of a firmware image, or report the
known/unknown instruction mix over it (the signal for code vs packed data).

    python -m aeon fw.bin --start 0x0A000 --count 48
    python -m aeon fw.bin --start 0x0A000 --bytes 4096 --stats
"""

import argparse
import collections
from pathlib import Path

from .decoder import decode_region


def anyint(s: str) -> int:
    return int(s, 0)


def main() -> None:
    ap = argparse.ArgumentParser(prog="aeon", description="AEON R2 disassembler")
    ap.add_argument("image", help="firmware image file")
    ap.add_argument("--start", type=anyint, default=0, help="start offset (e.g. 0x0A000)")
    ap.add_argument("--base", type=anyint, default=0, help="load address of file offset 0")
    ap.add_argument("--count", type=anyint, default=None, help="number of instructions")
    ap.add_argument("--bytes", type=anyint, default=None, dest="nbytes", help="byte span")
    ap.add_argument("--stats", action="store_true", help="summarise known/unknown mix")
    args = ap.parse_args()

    data = Path(args.image).read_bytes()
    if args.count is None and args.nbytes is None:
        args.count = 32

    def region():
        return decode_region(data, args.start, base=args.base, count=args.count, nbytes=args.nbytes)

    if args.stats:
        known = unknown = 0
        mn = collections.Counter()
        for ins in region():
            if ins.known:
                known += 1
                mn[ins.mnemonic] += 1
            else:
                unknown += 1
        total = known + unknown or 1
        print(
            f"region 0x{args.start:06X}: {known} known / {unknown} unknown "
            f"({known / total * 100:.1f}% known)"
        )
        for name, c in mn.most_common(12):
            print(f"  {name:10} {c}")
        return

    for ins in region():
        print(ins)


if __name__ == "__main__":
    main()
