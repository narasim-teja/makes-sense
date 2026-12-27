"""The program with HP's firmware round it, on the emulator: a new image over another's RAM, the panel with and without a source, and
the canvas while the firmware wants the screen. Light model, noting picture (tests/chip_program.py)."""

import pytest
from chip_program import HEAD, Chip, Untagged, started, with_light_model
from mt9700 import osd, riu, scaler
from scaler import STACK
from tiles.chip import buttons, program
from tiles.chip.blob import MAGIC

from hp_m27f import buttons as keys
from hp_m27f import display, far, mailbox, ram, research, stub

BYTE = 0x45  # the firmware's burn-in byte as it was: its flag clear, other bits set
EDGE = scaler.FRAME_EDGE[:2]  # where Chip's banks have the frame edge bit
PAINT = 0x5A17C0DE


@pytest.fixture(scope="module")
def images():
    from aeon import gcc

    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    return {
        "seen": with_light_model("seen_picture.c"),
        "blind": with_light_model("no_picture.c"),
        "real": far.build(),
    }


def burn_in(c: Chip) -> int:
    return c.held[keys.BURN_IN_AT]


def with_byte(c: Chip) -> Chip:
    c.held[keys.BURN_IN_AT] = BYTE
    return c


class Source:
    """The frame edge bit, moving each tick while a source sends."""

    def __init__(self, c: Chip):
        self.c, self.there, self.odd = c, False, 0
        self.rest = c.banks[EDGE]

    def pass_(self, ms=8, ticks=1):
        for _ in range(ticks):
            self.odd ^= self.there
            self.c.banks[EDGE] = scaler.FRAME_EDGE[2] * self.odd
            self.c.tick(after=ms)


# ---------------------------------------------------------------- a new image


def handed_on(image, noise: int) -> Chip:
    """The chip as a soft power cycle after a flash leaves it: RAM another image's, whose world runs, holds the panel and has the
    buttons, and the stub's word that keeps the tick going."""
    c = Chip(image, garbage=noise)
    with_byte(c).held[keys.BURN_IN_AT] = BYTE | keys.BURN_IN_BIT
    for name, value in {
        "MAGIC": MAGIC,
        "RUNNING": 1,
        "STAGE": noise % 8,
        "DISPLAY": keys.BURN_IN_HELD << 16 | BYTE,
    }.items():
        c.put(name, value)
    for at, value in (
        (stub.KEYS_AT, stub.KEYS_MAGIC),
        (mailbox.FAR_TICK, mailbox.TICK_MAGIC),
        (research.GRID_AUTO, research.AUTO_MAGIC | 4),
    ):
        c.m.write(at, value.to_bytes(4, "little"), width=4)
    return c


@pytest.mark.parametrize("noise", range(1, 7))
@pytest.mark.parametrize("request_", ["TICK", "ABOUT", "SELFTEST", "ECO"])
def test_a_new_image_forgets_the_last_ones_world(images, noise, request_):
    c = handed_on(images["real"], noise)
    before = {n: c.head(n) for n in ("T", "STEPS", "STAGE")}
    asked = program.OPS["RUN"] | 1 << 8
    got = c.far(request_, asked)
    assert burn_in(c) == BYTE and c.head("DISPLAY") == 0
    assert c.word(stub.KEYS_AT) == c.word(mailbox.FAR_TICK) == c.word(research.GRID_AUTO) == 0
    assert c.head("MAGIC") == c.head("RUNNING") == 0
    assert {n: c.head(n) for n in before} == before  # not a stage of it was run
    if request_ == "ABOUT":
        assert got == tuple(
            int.from_bytes(images["real"].image[k : k + 4], "little") for k in (8, 12)
        )
    if request_ == "ECO":
        assert got == (program.REFUSED, 0)  # there is no world to run: START first


def test_a_new_image_starts_a_world_of_its_own(images):
    c = handed_on(images["seen"], 3)
    assert c.far("ECO", program.OPS["START"] | 2 << 8) == (0, 0)
    c.far("ECO", program.OPS["RUN"] | 1 << 8)
    c.far("ECO", program.OPS["SHOW"] | 1 << 8)
    for _ in range(100):
        c.tick()
    assert (
        c.head("LAND") == 2 and c.head("STEPS") >= 2 and c.seen("done") > 0 and c.seen("torn") == 0
    )


def test_the_same_image_goes_on_with_its_world(images):
    """After a soft power cycle its statics are there, and the stub ticks again."""
    c = started(images["blind"])
    c.far("ABOUT")  # the image's first request: it forgets, so the world is started after it
    c.ask("START", 1)
    c.ask("RUN", 1)
    c.run_for(600)
    steps = c.head("STEPS")
    c.ms = 0  # the firmware's count begins again
    for _ in range(100):
        c.ms += 8
        c.far("TICK")
    assert c.head("LAND") == 1 and c.head("STEPS") > steps


def test_the_displays_word_keeps_its_place():
    """A new image gives back the panel the last one held, so both must look for the byte in one place."""
    assert HEAD["DISPLAY"] == ram.WORLD.at + 32 == 0xB0007420


# ---------------------------------------------------------------- the panel


def test_the_panel_is_held_at_once_when_no_source_was_there(images):
    c = with_byte(started(images["blind"]))
    s = Source(c)
    s.pass_(500, 8)
    assert burn_in(c) == BYTE  # world mode is off: the monitor as it was
    assert c.ask("WORLD", 1) == (0, 0b001)
    s.pass_()
    assert burn_in(c) == BYTE | keys.BURN_IN_BIT and c.ask("WORLD", 1) == (0, 0b011)


def test_a_source_that_returns_has_the_byte_back_exactly(images):
    c = with_byte(started(images["blind"]))
    s = Source(c)
    s.there = True
    s.pass_(8, 20)
    assert c.ask("WORLD", 1) == (0, 0b101)
    s.pass_(8, 20)
    assert burn_in(c) == BYTE
    s.there = False
    s.pass_(500, 5)
    assert burn_in(c) == BYTE  # gone for less than LOST_MS
    s.pass_(500, 3)
    assert burn_in(c) == BYTE | keys.BURN_IN_BIT
    s.there = True
    s.pass_(8, 3)
    assert burn_in(c) == BYTE and c.head("DISPLAY") == 0
    assert c.ask("WORLD", 1)[1] == 0b101  # and world mode is still on
    c.ask("WORLD", 0)
    assert burn_in(c) == BYTE


def test_a_pause_of_the_tick_is_not_a_source_gone(images):
    """The tick was off for a while: what it last saw of the source says nothing."""
    c = with_byte(started(images["blind"]))
    s = Source(c)
    s.there = True
    s.pass_(8, 20)
    c.ms += 60_000
    c.ask("WORLD", 1)
    for _ in range(300):
        s.pass_()
        assert burn_in(c) == BYTE
    c.ms += 60_000
    s.there = False
    s.pass_(500, 5)
    assert burn_in(c) == BYTE
    s.pass_(500, 3)
    assert burn_in(c) == BYTE | keys.BURN_IN_BIT


def test_with_no_source_for_long_the_monitor_may_sleep(images):
    c = with_byte(started(images["blind"]))
    c.ask("RUN", 0)
    s, every = Source(c), 2_900  # ms: often enough that the tick is not taken to have stopped
    s.pass_(every, 3)
    c.ask("WORLD", 1)
    began = c.ms
    while c.ms + every - began < buttons.LIMIT_MS:
        s.pass_(every)
        assert burn_in(c) == BYTE | keys.BURN_IN_BIT
    s.pass_(every)
    assert burn_in(c) == BYTE and c.word(stub.KEYS_AT) == 0
    s.pass_(every, 5)
    assert burn_in(c) == BYTE  # world mode is over


# ---------------------------------------------------------------- the screen, and the stack


def test_show_waits_while_a_firmware_window_is_up(images):
    c = started(images["seen"])
    menu = riu.bus_address(osd.window_register(1, 0x00))
    ours = riu.bus_address(osd.window_register(display.WINDOW, 0x00))
    c.held[menu] = 1
    c.ask("SHOW", 1)
    c.run_for(600)
    assert c.seen("begun") == 0 and c.head("STEPS") >= 2 and not c.held.get(ours, 0) & 1
    c.held[menu] = 0
    c.run_for(300)
    assert c.seen("done") > 0 and c.held[ours] & 1 and c.seen("torn") == 0


def test_nothing_is_drawn_of_a_world_that_is_no_more(images):
    c = started(images["seen"])
    c.ask("SHOW", 1)
    c.run_for(300)
    begun = c.seen("begun")
    ours = riu.bus_address(osd.window_register(display.WINDOW, 0x00))
    assert c.held[ours] & 1
    c.put("MAGIC", 0)
    c.run_for(300)
    assert c.seen("begun") == begun
    assert not c.held[ours] & 1  # the screen is the firmware's again


def test_only_the_flag_is_put_back(images):
    """What RAM held may look like a saved byte: the byte's other bits are the firmware's, whatever it says."""
    c = with_byte(started(images["blind"]))
    c.put("DISPLAY", keys.BURN_IN_HELD << 16 | 0xFF & ~keys.BURN_IN_BIT & ~BYTE)
    c.ask("WORLD", 0)
    assert burn_in(c) == BYTE and c.head("DISPLAY") == 0


def test_the_report_says_how_deep_a_request_went(images):
    """The stack is painted under a request, and what is still paint after it was not reached."""
    c = Chip(images["real"])
    c.m.tags = Untagged()
    c.far("ABOUT")
    c.far("ECO", program.OPS["START"])
    floor = display.DISPLAY.regions.shared.end
    reached = next(a for a in range(STACK - 0x700, STACK, 4) if c.word(a) != PAINT)
    assert STACK - 0x700 > floor and c.word(reached - 4) == PAINT
    called_at = reached + c.report("STACK")  # the stack pointer the request was served from
    assert reached + 64 < called_at <= STACK
    deepest = c.report("STACK")
    c.far("ECO", program.OPS["RUN"])
    assert c.report("STACK") == deepest  # the deepest so far is kept
