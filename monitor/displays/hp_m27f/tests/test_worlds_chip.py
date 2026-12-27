"""The worlds' picture as the chip runs it: the program's own code on the emulator (tests/machine.py), from RAM that holds noise,
against tiles.worlds and tiles.canvas, every cell and every palette entry. The build for a computer (tiles/tests/test_chip_worlds.py) cannot show
what this does: the AEON loads little-endian and GCC assumes big-endian (aeon.openrisc), and here a read of another width than the
write it reads is refused."""

from unittest.mock import ANY

import machine
import numpy as np
import pytest
from mt9700 import osd, riu
from tiles import atlas, canvas, gait, garden, landscape, live, palette, worlds
from tiles import ecosystem as eco
from tiles.chip import blob, plan, reference, state, tables
from tiles.chip import program as numbers

from hp_m27f import display, far, ram, stub

PASS = 8  # ms: what the firmware's main loop takes between two far ticks (measured)
LANDS = range(len(tables.NAMES))
CODES = display.DISPLAY.codes
PORTS = {
    riu.bus_address(r): k for k, r in enumerate((osd.PORT_DATA, osd.CODE_HIGH, osd.PORT_SELECT))
}


@pytest.fixture(scope="module")
def program():
    from aeon import gcc

    if not gcc.available() or not machine.available():
        pytest.skip("no compiler")
    return far.build().program


class Panel:
    """The program running, and what it has written to the OSD's port: cells, font RAM, palette."""

    def __init__(self, program, seed: int, model: int = 1):
        unit = [f.name for f in far.FILES].index("eco_net.c")
        # the model's step copies its blob by words and reads the halves and bytes they hold (tests/test_chip_step.py)
        self.m = machine.Machine(
            program,
            seed,
            {display.BLOB_AT: blob.blob(blob.untrained(model))},
            (f"_u{unit}_", "eco_"),
        )
        self.m.state["ms"] = 5_000
        self.m.write(stub.KEYS_AT + 4, 0xFF, 1)  # no button down
        self.code, self.attr, self.font, self.colour = {}, {}, {}, {}
        self.select = self.high = self.addr = self.n = self.entry = 0
        self.reach, self.look = 0, None
        self.rule, self.drew = live.Display(CODES, None), set()

    def ask(self, name, arg=0):
        at = self.m.program["far_answer"]
        self.m.write(at, 0), self.m.write(at + 4, 0)
        self._call("program_request", numbers.OPS[name] | arg << 8)
        if name in ("START", "SHOW", "NEW"):
            self.adopt()
        return self.m.word(at), self.m.word(at + 4)

    def _call(self, name, *args):
        self.m.call(name, *args, watched=(self.report_at("FRAMES"), self._drawn))
        self.reach = max(self.reach, self.m.reach)
        self._panel()

    def _panel(self):
        for a, v in self.m.port().tolist():
            self._port(PORTS[a], v)

    def _drawn(self):
        """A frame has just been done: the model has written nothing since it began."""
        self._panel()
        if self.report("FRAMES"):
            v = self.view()
            self.rule.groups = palette.world_groups(v.world.name)
            self.rule.show(worlds.inks(v), worlds.colours(v), self.drew)
            self.drew = set()
        if self.look and self.report("FRAMES"):
            look, self.look = self.look, None
            look(self)

    def _port(self, port, v):
        if port == 2:
            self.select = v & 31
        elif port == 1:
            self.high = v
        elif self.select == osd.PORT_ADDRESS:
            self.addr, self.n = self.high << 8 | v, 0
        elif self.select == osd.PORT_CODE:
            self.code[self.addr] = (self.high & 15) << 8 | v
        elif self.select == osd.PORT_ATTR:
            self.attr[self.addr] = v
            self.drew.add(self.addr - display.CELL_BASE)
        elif self.select == osd.PORT_FONT:
            self.font[self.addr, self.n] = v
            self.n += 1
        elif self.select == osd.PORT_PALETTE_INDEX:
            self.entry, self.n = v, 0
        elif self.select == osd.PORT_PALETTE_B:
            self.colour[self.entry, 2 - self.n] = v
            self.n += 1

    def tick(self):
        self.m.state["ms"] += PASS
        self._call("program_tick")

    def head(self, name):
        return self.m.word(display.PLAN["head"].at + 4 * plan.WORLD_HEAD.index(name))

    def report_at(self, name):
        return display.PLAN["report"].at + 4 * plan.REPORT.index(name)

    def report(self, name):
        return self.m.word(self.report_at(name))

    def static(self, name, k=0):
        (at,) = [
            a
            for n, a in self.m.program.symbols.items()
            if n.endswith(f"_{name}") and a >= machine.RAM_AT
        ]
        return self.m.word(at + 4 * k)

    def area(self, name, dtype):
        a = display.PLAN[name]
        return np.frombuffer(self.m.read(a.at, a.size), dtype).astype(np.int64)

    def adopt(self):
        """A frame was given up, or drawn from a state that changed under it: the rule goes on from what the cells and the made groups
        are at now, whatever inks they were drawn from."""
        r = self.rule
        r.pick, r.made = (
            self.area("pick", "u1").tolist(),
            self.area("made", "u1").reshape(live.LIVE, -1),
        )
        r.gain = [self.static("gain", k) for k in range(live.LIVE)]
        r.clearing = {k for k in range(live.LIVE) if self.static("clearing") >> k & 1}
        r.hash = [ANY] * canvas.CELLS
        self.drew = set()

    def put(self, name, k, value):
        self.m.write(display.PLAN[name].at + 4 * k, value)

    def frame(self, look=lambda p: None):
        """Far ticks until the next frame is done, looked at then."""
        self.look = look
        for _ in range(300):
            self.tick()
            if self.look is None:
                return
        raise AssertionError("no frame")

    def settled(self):
        """The next frame that begins from now on, looked at: one under way is let end."""
        if self.static("drawing"):
            self.frame(Panel.adopt)
        self.frame(check)

    def view(self) -> worlds.View:
        """The rule's view of the world as RAM holds it, at the last frame's start."""
        world, t = atlas.WORLDS[tables.NAMES[self.head("LAND")]], self.head("T")
        words = self.area("column", "<u4").reshape(-1, state.COLUMN_WORDS)
        assert (eco.MOIST, eco.KIND, eco.GROWTH, eco.HEALTH, eco.SNOW) == tuple(range(5))
        moist, kind = words[:, 0] & (1 << state.KIND_SHIFT) - 1, words[:, 0] >> state.KIND_SHIFT
        who = (
            self.area("creature", "<u4").reshape(-1, state.CREATURE_WORDS)[:, 1]
            & (1 << state.MODE_SHIFT) - 1
        )
        cast = []
        for x, v, rest in self.area("gait", "<i2").reshape(-1, 3).tolist():
            how = rest >> 8 & 0xFF
            cast.append(gait.Walker(x, v, rest & 0xFF, bool(how & 1), bool(how >> 1 & 1), how >> 2 & 7, how >> 5))  # fmt: skip
        began, period = self.static("began"), self.static("step_period")
        since = began - self.static("step_ms")
        return worlds.View(
            world, world.land(self.head("SEED") & 0xFFFF), self.area("glob", "<i4"), self.area("ground", "<i4"),
            np.stack([moist, kind, *words[:, 1:].T], 1), who, cast, *reference.turns(t), t, began // landscape.FLICKER_MS,
            landscape.GLIDE_ONE if not period or since >= period else (since << 8) // period, self.area("sprouted", "<u2"),
        )  # fmt: skip


def check(p: Panel) -> worlds.View:
    """The panel shows the rule's frame: every cell's glyph and attribute, every palette entry."""
    v = p.view()
    cells, pick = canvas.cells(worlds.inks(v)), p.rule.pick
    bad = []
    for c in range(canvas.CELLS):
        at = display.CELL_BASE + c
        font = osd.font_address(p.code[at])
        glyph = bytes(p.font[font, j] for j in range(canvas.GLYPH_BYTES))
        if glyph != canvas.glyph(p.rule.values(pick[c])[cells[c]]) or p.attr[at] != osd.attribute(pick[c]):  # fmt: skip
            bad.append(divmod(c, landscape.COLS))
    where = f"{v.world.name} t {v.t} phase {v.phase}"
    assert not bad, f"{where}: {len(bad)} wrong cells of {canvas.CELLS}: {bad[:12]}"
    want = worlds.colours(v)[p.rule.entries().reshape(-1)]
    got = np.array([[p.colour[e, ch] for ch in range(3)] for e in range(len(want))])
    assert (got == want).all(), f"{where}: entries {np.flatnonzero((got != want).any(1))[:12]}"
    return v


@pytest.mark.parametrize("land", LANDS)
@pytest.mark.parametrize("noise", [1, 2, 3])
def test_the_first_frame_after_a_start_is_the_rules(program, land, noise):
    """START and SHOW, RAM holding noise: 0 wrong cells of 600."""
    p = Panel(program, 10 * noise + land)
    assert p.ask("START", land) == (0, 0)
    p.ask("SHOW", 1)
    seen = []
    p.frame(lambda p: (check(p), seen.append(p.report("FRAMES"))))
    assert seen == [1]


@pytest.mark.parametrize("land", LANDS)
def test_every_frame_of_a_running_world_is_the_rules(program, land):
    """The far tick steps the model and draws, under every button: frames at a step and between steps."""
    p = Panel(program, 77 + land)
    p.ask("START", land)
    p.ask("SHOW", 1)
    p.ask("RUN", 1)
    phases = set()
    for name in ("SEED", "CALL", "RAIN", "SUN"):
        p.ask("BUTTON", garden.ACTIONS.index(name))
        for _ in range(9):
            p.frame(lambda p: phases.add(check(p).phase))
    assert p.head("STEPS") >= 6 and len(phases) > 12
    assert p.report("REDRAWS") == 0


@pytest.mark.parametrize("land", LANDS)
def test_every_season_light_and_weather_is_the_rules(program, land):
    """The state set by hand between steps: hard rain and snowfall, snow in drifts, lakes high and low, each season, day and night."""
    p = Panel(program, 99 + land)
    p.ask("START", land)
    p.ask("SHOW", 1)
    p.frame()
    q24 = lambda x: round(float(x) * 2**24)
    rng = np.random.default_rng(land)
    for k in range(16):
        p.ask("STEPS", 1)
        p.put("glob", 0, q24((0.97, 0.1, 0.6, 0.8)[k % 4]))
        p.put("glob", 1, q24(rng.uniform(-1, 1)))
        p.put("glob", 2, q24((0.1, 0.7)[k // 2 % 2]))
        if k % 5 == 3:
            p.put("glob", 3, int(rng.integers(330, 500)) << 16)
        for c in range(eco.COLS):
            p.put(
                "column",
                state.COLUMN_WORDS * c + 3,
                q24(abs((c + 7 * k) % 40 - 20) / 20 if k % 3 else 0),
            )
            p.put(
                "column",
                state.COLUMN_WORDS * c,
                int(rng.integers(0, 5)) << state.KIND_SHIFT | q24(rng.random()),
            )
        p.m.write(
            display.PLAN["head"].at + 4 * plan.WORLD_HEAD.index("T"), k * eco.DAY // 2 + k * 211
        )
        p.settled()


def test_a_new_world_is_drawn_whole_over_the_last(program):
    p = Panel(program, 5)
    p.ask("START", 0)
    p.ask("SHOW", 1)
    p.ask("RUN", 1)
    for k in range(5):
        p.frame()
        assert p.ask("NEW", 4242 + k) == (0, 0)
        p.frame(check)
        assert p.head("LAND") == (k + 1) % len(LANDS)


def test_the_firmwares_font_writes_and_a_display_taken_away_leave_no_wrong_cell(program):
    p = Panel(program, 6)
    p.ask("START", 2)
    p.ask("SHOW", 1)
    p.ask("RUN", 1)
    for _ in range(3):
        p.frame()
    p.m.write(stub.FONTS_AT, 7)
    p.adopt()
    for f in [f for f in p.font if f[1] == 0][:200]:  # what the firmware's text left there
        for j in range(canvas.GLYPH_BYTES):
            p.font[f[0], j] = 0x3C
    p.frame(check)
    p.tick()
    p.ask("SHOW", 0)
    for _ in range(40):
        p.tick()
    p.ask("SHOW", 1)
    p.frame(check)


def test_the_stack_stays_clear_of_the_paint_floor(program):
    p = Panel(program, 3)
    p.ask("START", 2)
    p.ask("SHOW", 1)
    p.ask("BUTTON", garden.ACTIONS.index("RAIN"))
    p.ask("RUN", 1)
    for _ in range(25):
        p.frame()
    floor = ram.SHARED.end
    print(
        f"deepest stack {p.reach} bytes under the main loop's; {machine.STACK - p.reach - floor} over the floor"
    )
    assert (
        machine.STACK - p.reach > floor + 2048
    )  # an interrupt's worst depth: 2,128 B with the stub's frame
