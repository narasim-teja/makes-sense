"""Read the HP M27f's firmware, build the image that holds the worlds, and print the steps that start them.

Reading a dump (firmware.bin beside this package, or --dump FILE):
python -m hp_m27f text "HP M27f"           # the firmware's own font, as ASCII art
python -m hp_m27f cells 0x7C648 8 --bpp 1  # glyph cells a load_font call streams
python -m hp_m27f osd                      # OSD routines and the registers each touches
python -m hp_m27f free                     # windows and font slots the firmware leaves unused
python -m hp_m27f disasm 0x3544C 40        # disassemble at an address

Building, into a new file:
python -m hp_m27f patch worlds.bin             # the dump with the worlds: stub, program and model
python -m hp_m27f patch worlds.bin --model M   # another model: its blob, or a trained run's folder

Driving a monitor that holds it. These only print steps, for `serdb run` (probes/):
python -m hp_m27f worlds start island > steps.txt
python -m hp_m27f worlds answer < out.txt  # what serdb run printed, decoded
"""

import argparse
import collections
import sys
from pathlib import Path

from mt9700 import riu
from mt9700.osd import BPPS, CELL_H, Rows
from tiles.chip import blob, plan, program

from . import access, display, drive, far, mailbox, osd, patch, serdb, stub, usage
from .image import DUMP, Image

SHADES = " .:-=+*#"  # enough for 3 bpp
OSD_BANKS = (0x101C, 0x101D)  # control and data port; windows


def number(text: str) -> int:
    return int(text, 0)


def show(cells: list[Rows], bpp: int) -> None:
    for r in range(CELL_H):
        step = (len(SHADES) - 1) // ((1 << bpp) - 1)
        print("  ".join("".join(SHADES[p * step] for p in c[r]) for c in cells))


# ---- reading the firmware ----------------------------------------------------------


def text(args) -> None:
    glyphs = [osd.glyph(args.image, ord(ch)) for ch in args.text]
    show([g.rows for g in glyphs], 1)
    advances = (f"{ch}={g.advance}" for ch, g in zip(args.text, glyphs, strict=True))
    print("advance:", " ".join(advances))


def cells(args) -> None:
    show(osd.cells(args.image, args.src, args.count, args.bpp), args.bpp)


def routines(args) -> None:
    p = args.image.program
    touched = collections.defaultdict(set)
    for a in access.accesses(p):
        if riu.bank(a.reg) in OSD_BANKS:
            touched[a.function].add(a.reg)
    for r in osd.ROUTINES:
        regs = " ".join(f"{x:#x}" for x in sorted(touched.get(r.entry, ())))
        print(
            f"0x{r.entry:05X}  {r.signature:44} {len(p.callers.get(r.entry, [])):4} callers  {regs}"
        )


def free(args) -> None:
    p = args.image.program
    windows, unresolved = usage.windows(p)
    for w in windows:
        bases = ", ".join(f"{b:#05x}" for b in sorted(w.cell_bases)) or "never set"
        used = " ".join(["shown"] * w.shown + ["drawn"] * w.drawn_into)
        used = used or f"used, by no call found here: {usage.SEEN.get(w.index)}"
        print(f"window {w.index}: first cell {bases:14} {'UNUSED' if w.unused else used}")
    loads, unresolved_loads = usage.font_loads(p)
    starts, _ = usage.text_slot_starts(p)
    runs = ", ".join(f"{r.start:#05x}-{r.stop - 1:#05x}" for r in usage.never_loaded(loads))
    print(f"font slots never loaded (of 0x000-0x3ff): {runs}")
    print(f"text is rasterised upward from slots {', '.join(f'{x:#x}' for x in sorted(starts))}")
    for u in unresolved + unresolved_loads:
        print(f"  unresolved at 0x{u.at:05X}: {u.what}")


def disasm(args) -> None:
    for ins in args.image.program.listing(args.addr, args.count):
        print(ins)


# ---- building the image ------------------------------------------------------------


def build(args) -> None:
    image = far.build().image
    data = [(stub.FAR_AT, image), display.placed(blob.blob(blob.model(args.model)))]
    print("\n".join(patch.write_patched(args.dump, args.out, data)))
    length, crc = (int.from_bytes(image[k : k + 4], "little") for k in (8, 12))
    print(f"`worlds about` answers cycles {length}, sum {crc:#010x} once a monitor holds it")


# ---- driving the worlds ------------------------------------------------------------


def on(text: str) -> bool:
    return {"on": True, "off": False}[text]


def steps(args) -> None:
    print(serdb.script(args.ask(args)), end="")


def answer(args) -> None:
    for a in mailbox.answers(sys.stdin.read()):
        print(drive.said(a))


def drivers(sub) -> None:
    """The subcommands of `worlds`: each a function of hp_m27f.drive."""

    def add(name: str, ask, about: str):
        s = sub.add_parser(name, help=about)
        s.set_defaults(run=steps, ask=ask)
        return s

    s = add("start", lambda a: drive.start(a.land), "a world, shown and running")
    s.add_argument("land", choices=drive.LANDS, nargs="?", default=drive.LANDS[0])
    add("stop", lambda a: drive.stop(), "the monitor as it was")
    add("about", lambda a: drive.about(), "the length and CRC-32 of the program the monitor holds")
    s = add("new", lambda a: drive.new(a.seed), "a new world, in the next land in turn")
    s.add_argument("seed", type=number, help="24 bits")
    s = add("year", lambda a: drive.year(a.minutes), "how long a year lasts")
    s.add_argument(
        "minutes", type=number, help=f"at most {program.YEAR_MOST}; 0: {program.YEAR_MINUTES}"
    )
    for name, ask, about in (
        ("run", drive.run, "let the world go on, or hold it still"),
        ("show", drive.show, "show it, or give the display back"),
        ("mode", drive.world_mode, "world mode: the buttons are the world's, the panel stays lit"),
    ):
        s = add(name, lambda a, ask=ask: ask(on(a.on)), about)
        s.add_argument("on", choices=("on", "off"))
    s = add("read", lambda a: drive.read(*a.names), "words of the program's report, in cycles")
    s.add_argument(
        "names", nargs="+", choices=plan.REPORT, metavar="NAME", help=", ".join(plan.REPORT)
    )
    s = sub.add_parser("answer", help="decode serdb run's output (stdin)")
    s.set_defaults(run=answer)


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="hp_m27f", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dump", type=Path, default=DUMP, help="the firmware's dump (firmware.bin)")
    sub = ap.add_subparsers(required=True)

    def reader(name: str, run, about: str):
        s = sub.add_parser(name, help=about)
        s.set_defaults(run=run, reads=True)
        return s

    s = reader("text", text, "a line in the firmware's own font")
    s.add_argument("text")
    s = reader("cells", cells, "glyph cells as load_font streams them")
    s.add_argument("src", type=number)
    s.add_argument("count", type=number)
    s.add_argument("--bpp", type=int, choices=BPPS, default=1)
    reader("osd", routines, "the OSD routines and the registers each touches")
    reader("free", free, "windows and font slots the firmware leaves unused")
    s = reader("disasm", disasm, "disassemble at an address")
    s.add_argument("addr", type=number)
    s.add_argument("count", type=number, nargs="?", default=40)

    s = sub.add_parser("patch", help="write a new file: the dump with the worlds in it")
    s.set_defaults(run=build)
    s.add_argument("out", type=Path, help="a new file; never overwritten")
    s.add_argument(
        "--model",
        type=Path,
        default=blob.MODEL,
        help="a model's blob, or a trained run's folder (default: the one the web page serves)",
    )
    s = sub.add_parser("worlds", help="steps that start and drive the worlds, for serdb run")
    drivers(s.add_subparsers(required=True))

    args = ap.parse_args()
    try:
        if getattr(args, "reads", False):
            args.image = Image.load(args.dump)
        args.run(args)
    except FileExistsError as e:
        ap.error(f"{e.filename} exists; patch writes only a new file")
    except FileNotFoundError as e:
        ap.error(f"{e.filename} is not there")
    except ValueError as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
