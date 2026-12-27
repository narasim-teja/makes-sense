"""The shared C where there is no chip: in a browser (web/wasm), or on the computer at hand (displays/example, tests/). RAM and the
blob are arrays (tiles/c/host), and the plan's addresses begin at 0."""

import subprocess
from collections.abc import Iterable
from pathlib import Path

from .. import canvas
from . import header, plan
from .ram import Regions

HERE = header.SOURCE / "host"
SHARED = (*header.PROGRAM, *header.PICTURE)
MEMORY = (HERE / "memory.c", HERE / "blob_file.c")
BLOB_ROOM = 1 << 18  # bytes: the kept model's blob is 147,492

# the page's and the tests': neither draws through the canvas, nor waits for a clock
DISPLAY = header.Display(
    regions=Regions.one(0, plan.needs()),
    cycles_per_ms=1,
    codes=tuple(range(0, 2 * (canvas.PER + canvas.CELLS), 2)),  # a glyph for every cell
    frame_ms=40,
    slice_ms=5,
    tick_ms=20,
)
PLAN = plan.plan(DISPLAY.regions)


def chip_header(d: header.Display = DISPLAY) -> str:
    return header.written(d, {"HOST_RAM": d.regions.work.end, "HOST_BLOB": BLOB_ROOM})


def compiled(
    cc: str, into: Path, main: Iterable[Path], shared: Iterable[str] = SHARED, d: header.Display = DISPLAY, flags: Iterable[str] = ()
) -> Path:  # fmt: skip
    """The program of these C files and the shared C's, built in the folder `into` with its chip.h."""
    (into / "chip.h").write_text(chip_header(d))
    main = [Path(f) for f in main]
    exe = into / main[0].stem
    run = subprocess.run(
        [
            cc, "-std=c11", "-Wall", "-Wextra", "-Werror", *flags, f"-I{into}", f"-I{header.SOURCE}", f"-I{HERE}",
            # GCC cannot see that decide (net_arith.h) always has a class to weigh; clang has no such warning to turn off
            "-Wno-unknown-warning-option", "-Wno-maybe-uninitialized",
            *map(str, (*main, *(header.SOURCE / f for f in shared), *MEMORY)), "-o", str(exe),
        ],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if run.returncode != 0:
        raise RuntimeError(run.stderr)
    return exe
