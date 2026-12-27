"""The worlds on the smallest display there is: this computer, with a picture for a panel. See README.md.

uv run --project ../../tiles python example.py island island.png
"""

import argparse
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

from tiles import canvas, ecosystem, garden, landscape
from tiles.chip import blob, host, plan
from tiles.chip.header import Display
from tiles.chip.ram import Regions

HERE = Path(__file__).resolve().parent
LANDS = tuple(ecosystem.BIOMES)

# What the shared C must know of this display. A real one's numbers come from its firmware: displays/hp_m27f/hp_m27f/display.py.
DISPLAY = Display(
    # RAM nothing else uses. Here it is one stretch; plan.needs() says how much of it each part takes.
    regions=Regions.one(0, plan.needs()),
    cycles_per_ms=1000,  # display.c counts in microseconds
    codes=tuple(range(0, 2 * (canvas.PER + canvas.CELLS), 2)),  # a glyph for every cell
    # how long a firmware may be held up; this one has nothing else to do
    frame_ms=40,
    slice_ms=5,
    tick_ms=20,
)


def build(cc: str, into: Path) -> Path:
    """The shared C, with this display's own two files."""
    return host.compiled(
        cc, into, [HERE / "main.c", HERE / "display.c"], d=DISPLAY, flags=["-O2", f"-I{HERE}"]
    )


def run(program: Path, land: str, buttons: str, model: Path = blob.MODEL) -> tuple[int, int, bytes]:
    """The land from its first world, a step for each button (a digit: garden.ACTIONS): the state's hash, the ms of the display's
    clock the picture is of, and the picture, three bytes a px."""
    pixels = program.with_suffix(".rgb")
    asked = [program, model, str(LANDS.index(land)), buttons, pixels]
    said = subprocess.run(asked, capture_output=True, text=True, check=True).stdout
    state, ms = map(int, said.split())
    return state, ms, pixels.read_bytes()


def png(rgb: bytes, w: int = landscape.W, h: int = landscape.H) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + rgb[3 * w * y : 3 * w * (y + 1)] for y in range(h))
    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8 bits each of red, green and blue
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", head)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    a = argparse.ArgumentParser(description="A world on a display that is a picture file.")
    a.add_argument("land", choices=LANDS)
    a.add_argument("png", type=Path, help="the file to write")
    a.add_argument(
        "--buttons",
        default="0" * 240,
        help="a digit a step, four steps a second: "
        + ", ".join(f"{k} {name.lower()}" for k, name in enumerate(garden.ACTIONS))
        + " (default: a minute of none)",
    )
    args = a.parse_args()
    if not args.buttons or set(args.buttons) - set("01234"):
        a.error("the buttons are digits from 0 to 4")
    cc = shutil.which("cc")
    if cc is None:
        a.error("it needs a C compiler, cc")
    with tempfile.TemporaryDirectory() as d:
        state, _, rgb = run(build(cc, Path(d)), args.land, args.buttons)
    args.png.write_bytes(png(rgb))
    print(f"{args.png}: {args.land} after {len(args.buttons)} steps, its state's hash {state}")


if __name__ == "__main__":
    main()
