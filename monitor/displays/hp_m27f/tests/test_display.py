"""The M27f's canvas (far/display.c) on the emulator: its register writes are mt9700.draw's, byte by byte; it steps aside for the
firmware's windows, sets itself up again after a reset, and gives the window and the code depths back as they were."""

import pytest
from aeon import gcc, harness
from mt9700 import draw, osd, riu

from hp_m27f import display, far, ram, stub

STACK = 0xB000BFFC
DEPTHS = bytes(
    (0xC6, 0x22, 0x00, 0x04)
)  # the firmware's code-depth thresholds, as read on the monitor
BUSY, OURS, EMPTY = range(3)  # display.h's canvas_state


class Riu:
    """The registers the canvas touches: a byte each, stores logged; the theme's entries in flash."""

    def __init__(self, header: bytes):
        self.regs: dict[int, int] = {}
        self.stores: list[tuple[int, int]] = []
        self.header = header

    def __call__(self, a, w, v):
        if v is not None:
            assert a >= riu.RIU_BASE and w == 1, f"store at {a:#x} width {w}"
            self.regs[a] = v
            self.stores.append((a, v))
            return None
        if a in range(display.THEME_TABLE, display.THEME_TABLE + 4 * display.THEME_ENTRIES):
            return theme(a - display.THEME_TABLE)
        off = a - stub.FAR_AT
        if 0 <= off < len(self.header):
            return int.from_bytes(self.header[off : off + w], "little")
        return int.from_bytes(bytes(self.regs.get(a + i, 0) for i in range(w)), "little")


def theme(k: int) -> int:
    return (37 * k + 5) & 0xFF


class Canvas:
    def __init__(self, image):
        self.io = Riu(image.image[: stub.FAR_HEADER])
        ours = range(ram.SCRATCH, 0xB000C000)
        self.low: dict[int, int] = {}  # the firmware's own RAM
        self.m = harness.Memory(image.program, ours, io=self._io, garbage=3)
        self.call(
            "far_main", far.REQUESTS["ABOUT"]
        )  # a first request zeroes the statics, as on the chip
        for i, v in enumerate(DEPTHS):
            self.io.regs[riu.bus_address(osd.FIRST_2BPP_CODE + i)] = v

    def _io(self, a, w, v):
        if a < 0xB0000000:
            return self.io(a, w, v)
        if v is None:
            return self.low.get(a, 0)
        self.low[a] = v
        return None

    def call(self, name, *args):
        return harness.call(self.m, name, *args, stack=STACK, limit=1_000_000)[0]

    def field(self, off: int, window: int = display.WINDOW) -> int:
        at = riu.bus_address(osd.window_register(window, off & ~1))
        return self.io.regs.get(at, 0) | self.io.regs.get(at + 1, 0) << 8

    def depths(self) -> bytes:
        return bytes(self.io.regs[riu.bus_address(osd.FIRST_2BPP_CODE + i)] for i in range(4))

    def wrote(self, name, *args) -> list[tuple[int, int]]:
        self.io.stores.clear()
        self.call(name, *args)
        return self.io.stores

    def made(self, writes: list[draw.Write]) -> list[tuple[int, int]]:
        """These writes as stores, on the registers as they are."""
        regs, out = dict(self.io.regs), []
        for reg, value, mask in writes:
            bus = riu.bus_address(reg)
            regs[bus] = regs.get(bus, 0) & ~mask & 0xFF | value
            out.append((bus, regs[bus]))
        return out


@pytest.fixture(scope="module")
def image():
    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    return far.build()


@pytest.fixture
def canvas(image) -> Canvas:
    return Canvas(image)


def test_a_glyph_a_cell_and_an_entry_are_the_pythons_writes(canvas):
    data = bytes((7 * k + 1) & 0xFF for k in range(osd.cell_bytes(2)))
    at = ram.WORK.at
    canvas.m.write(at, data)
    for code in (0, 0x2A6, 0x61E):
        want = canvas.made(draw.load_font(code, data))
        assert canvas.wrote("canvas_glyph", code, at) == want
    for cell, code, group in ((0, 0x3FE, 0), (599, 0x61E, 63)):
        want = canvas.made(draw.put_cell(display.CELL_BASE + cell, code, osd.attribute(group)))
        assert canvas.wrote("canvas_cell", cell, code, group) == want
    want = canvas.made(draw.palette(200, [(1, 2, 3)]))
    assert canvas.wrote("canvas_palette", 200, 1, 2, 3) == want


def test_it_is_set_up_out_of_sight_and_fills_the_panel(canvas):
    assert canvas.call("canvas_take") == EMPTY
    assert canvas.field(0x10) == display.CELL_BASE and canvas.field(0x12) == 40
    assert (canvas.field(0x08) & 0x3FFF, canvas.field(0x0A) & 0x3FFF) == (1920, 1080)
    assert canvas.field(0x08) >> 14 == canvas.field(0x0A) >> 14 == display.ZOOM - 1
    assert not canvas.field(0x00) & 1
    canvas.call("canvas_show")
    assert canvas.field(0x00) & 1
    assert canvas.call("canvas_take") == OURS


def test_it_steps_aside_for_a_firmware_window(canvas):
    canvas.call("canvas_take")
    canvas.call("canvas_show")
    menu = riu.bus_address(osd.window_register(1, 0x00))
    canvas.io.regs[menu] = 1
    for _ in range(2):
        assert canvas.call("canvas_take") == BUSY
        assert not canvas.field(0x00) & 1 and canvas.depths() == DEPTHS
    canvas.io.regs[menu] = 0
    assert canvas.call("canvas_take") == EMPTY


def test_it_sets_itself_up_again_after_the_firmware_resets_it(canvas):
    canvas.call("canvas_take")
    canvas.io.regs[riu.bus_address(osd.window_register(display.WINDOW, 0x11))] = 0
    assert canvas.call("canvas_take") == EMPTY
    assert canvas.field(0x10) == display.CELL_BASE


def test_given_back_it_is_as_it_was(canvas):
    canvas.call("canvas_take")
    canvas.call("canvas_show")
    sent = canvas.wrote("canvas_give")
    for off in range(0, 0x1C, 2):
        assert canvas.field(off) == display.WINDOW_BEFORE.get(off, 0), hex(off)
    assert canvas.depths() == DEPTHS and canvas.low[display.THEME_LOADED] == 0
    # the theme's entries, as the firmware's load_palette sends them: bytes 2, 1, 0 of each word
    data = riu.bus_address(osd.PORT_DATA)
    entries = [theme(4 * k + j) for k in range(display.THEME_ENTRIES) for j in (2, 1, 0)]
    assert [v for a, v in sent if a == data] == [0, *entries]
