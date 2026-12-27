"""The worlds' picture in C (c/worlds.c, worlds_back.c, worlds_front.c, gait.c) against tiles.worlds, tiles.gait, tiles.light and
tiles.canvas, bit for bit, built for the computer: every art pixel's ink, every palette entry, the groups chosen and the glyphs and
cells of runs of frames on a display that persists, for every world. (The computer cannot show a fault of byte order:
displays/hp_m27f/tests/test_worlds_chip.py runs the chip's own code.)"""

import subprocess
from dataclasses import dataclass, field

import numpy as np
import pytest
from host import built

from tiles import atlas, canvas, ecointeger, ecomodel, gait, landscape, live, palette, worlds
from tiles import ecosystem as eco
from tiles import garden as garden_world
from tiles.chip import blob, header, host, plan, state, tables
from tiles.chip.program import STEP_MS

NAMES = tables.NAMES
RAIN, SUN, SEED, CALL = 1, 2, 3, 4
CODES = host.DISPLAY.codes


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    d = tmp_path_factory.mktemp("worlds")
    # worlds_host.c includes worlds.c, to read its statics
    files = [f for f in header.PICTURE if f != "worlds.c"]
    exe = built(
        d, "worlds_host.c", *files, "eco_net.c", optimise="-O2", sanitize="undefined,address"
    )
    (d / "blob.bin").write_bytes(blob.blob(blob.untrained()))
    return exe


# ---------------------------------------------------------------- worlds to draw, and what the C is told of them


@dataclass
class Scene:
    """A world stepped by tiles.ecosystem's own rules, with what the picture keeps beside its state (tiles.play.Play does the same with the model)."""

    name: str
    seed: int = 5
    year: float = 0.5
    hour: float = 0.45
    commands: list = field(default_factory=list)
    want: list = field(default_factory=list)  # what each command must answer
    ms: int = 0

    def __post_init__(self):
        self.world = atlas.WORLDS[self.name]
        self.w = eco.new([self.seed], [eco.BIOMES[self.name]])
        self.w.t[:] = round(self.year * eco.YEAR_DAYS) * eco.DAY + round(self.hour * eco.DAY)
        self.cast = [gait.Walker()] * eco.SLOTS
        self.since = np.full(eco.COLS, landscape.LANDED)
        self.disp = live.Display(CODES, palette.world_groups(self.name))
        ground = self.ints().ground[0].numpy()
        self.commands.append(["L", NAMES.index(self.name), self.seed, *ground])
        self.commands.append(["R"])
        self.shown()

    def ints(self):
        return ecointeger.Ints.of(ecomodel.State.of(self.w, np.zeros(1, int)))

    def shown(self):
        """The state as it now is has just been reached by a step."""
        s = self.ints()
        beasts = worlds.beasts(s.creature[0].numpy())
        self.cast = gait.step(self.cast, beasts, self.world.skins)
        self.commands.append(["S", int(self.w.t[0]), *state.pack(s)])
        self.want.append(("walkers", self.cast))

    def step(self, press=0, n=1):
        for _ in range(n):
            had = self.w.column[0, :, eco.KIND] > 0
            eco.step(self.w, np.full(1, press))
            now = self.w.column[0, :, eco.KIND] > 0
            self.since = np.where(now & ~had, 0, np.minimum(self.since + STEP_MS, landscape.LANDED))
            self.ms += STEP_MS
            self.shown()

    def put(self, cast):
        """These walkers, whatever the state's animals did."""
        self.cast = [*cast, *[gait.Walker()] * (eco.SLOTS - len(cast))]
        self.commands.append(["A", *(x for w in self.cast for x in packed(w))])

    def view(self, phase=256):
        ms = phase * STEP_MS >> 8
        # what the chip keeps: LANDED once it has long stood
        since = np.where(
            self.since >= landscape.LANDED,
            landscape.LANDED,
            np.minimum(self.since + ms, landscape.LANDED - 2),
        )
        frame = (self.ms + ms) // landscape.FLICKER_MS
        return worlds.View.of(self.w, self.world, cast=self.cast, frame=frame, phase=phase, sprouted=since)  # fmt: skip

    def frame(self, phase=256, inks=False):
        v = self.view(phase)
        self.commands.append(["F", v.t, v.frame, v.phase, int(inks), *v.sprouted])
        self.want.append(("frame", v, worlds.inks(v), inks))
        return v


def packed(w: gait.Walker) -> list[int]:
    return [w.x, w.v, w.depth, w.left | w.run << 1 | w.act << 2 | w.count << 5]


def screens(setup_ops, frames_ops):
    """What the panel shows after each frame (each cell's glyph bytes and attribute), replaying the writes; and the
    canvas's promise: no glyph is loaded into a code a cell shows."""
    glyph, cell, out = {}, {}, []
    for op in setup_ops:
        glyph[op[1]] = op[2]
    for ops in frames_ops:
        for op in ops:
            if op[0] == "load":
                assert op[1] not in {code for code, _ in cell.values()}, (
                    f"code {op[1]} loaded while shown"
                )
                glyph[op[1]] = op[2]
            else:
                cell[op[1]] = (op[2], op[3])
        out.append({c: (glyph[code], attr) for c, (code, attr) in cell.items()})
    return out


def answers(exe, commands):
    text = "\n".join(
        " ".join(map(str, (int(x) if not isinstance(x, str) else x for x in c))) for c in commands
    )
    out = subprocess.run(
        [str(exe), str(exe.with_name("blob.bin"))], input=text + "\n", capture_output=True, text=True, check=False
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-2000:]
    got, cur = [], {"P": [], "ops": [], "ink": []}
    inking = False
    for line in out.stdout.splitlines():
        tag = line[0]
        if tag == "W":
            got.append(np.array(line.split()[1:], np.int64).reshape(-1, 4))
        elif tag == "I":
            inking = True
        elif tag == "N":
            got.append(cur)
            cur = {"P": [], "ops": [], "ink": []}
        elif tag == "P":
            p = [int(x) for x in line.split()[1:]]
            cur["P"].append((p[0], p[1:]))
        elif tag == "G":
            p = line.split()
            cur["ops"].append(("load", int(p[1]), bytes(int(x) for x in p[2:])))
        elif tag == "C":
            cur["ops"].append(("cell", *map(int, line.split()[1:])))
        else:
            assert inking
            cur["ink"].append(np.array(line.split(), np.int64))
    return got


def check(exe, scene: Scene) -> dict:
    """The C's answers are the rule's; how many cells it drew, and how many of those had to be."""
    got = answers(exe, scene.commands)
    assert len(got) == len(scene.want)
    palette_shown = np.full((canvas.GROUPS * canvas.PER, 3), -1)
    frames, needed, before = [], [], None
    cells = lambda ops: {op[1] for op in ops if op[0] == "cell"}
    for k, (g, w) in enumerate(zip(got, scene.want, strict=True)):
        if w[0] == "walkers":
            want = np.array([packed(x) for x in w[1]])
            bad = np.flatnonzero((g != want).any(1))
            assert not len(bad), (
                f"{scene.name} answer {k}: walker {bad[0]} is {g[bad[0]]}, the rule's {want[bad[0]]}"
            )
            continue
        _, v, ink, looked = w
        if looked:
            mine = np.array(g["ink"])
            bad = np.argwhere(mine != ink)
            name = lambda i: worlds.INKS[i] if i < worlds.NINKS else i
            assert not len(bad), (
                f"{scene.name} t {v.t} phase {v.phase}: {len(bad)} pixels differ, first (y, x) "
                + ", ".join(f"{(int(y), int(x))} C {name(mine[y, x])} rule {name(ink[y, x])}" for y, x in bad[:: max(1, len(bad) // 6)][:6])
            )  # fmt: skip
        for e, rgb in g["P"]:
            palette_shown[e] = rgb
        # the rule draws what the C drew, and whatever else has to be
        scene.disp.groups = palette.world_groups(v.world.name)
        shown = scene.disp.show(ink, worlds.colours(v), cells(g["ops"]))
        px = canvas.cells(ink)
        needed.append(canvas.CELLS if before is None else int((px != before).any(1).sum()))
        before = px
        assert (palette_shown == shown.palette).all(), f"{scene.name} t {v.t}: palette"
        frames.append((g["ops"], shown.ops))
    setup = [("load", c, d) for c, d in scene.disp.setup()]
    a, b = screens(setup, [f for f, _ in frames]), screens(setup, [f for _, f in frames])
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        bad = [c for c in range(canvas.CELLS) if x.get(c) != y.get(c)]
        assert not bad, f"{scene.name} frame {k}: cells {bad[:8]} differ"
    for k, (mine, rule) in enumerate(frames):
        missed = cells(rule) - cells(mine)
        assert not missed, f"{scene.name} frame {k}: cells {sorted(missed)[:8]} not drawn again"
    return {
        "drawn": [len(cells(f)) for f, _ in frames],
        "needed": needed,
        "made": scene.disp.gain,
    }


def weather(s: Scene, rain=None, warmth=None, snow=None, wind=None):
    w = s.w
    if rain is not None:
        w.rain[:] = rain
    if warmth is not None:
        w.warmth[:] = warmth
    if wind is not None:
        w.wind[:] = wind
    if snow is not None:
        w.column[0, :, eco.SNOW] = snow
    s.shown()


# ---------------------------------------------------------------- every pixel


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("year", [0, 0.25, 0.5, 0.75])
def test_every_pixel_is_the_rules_in_each_season_and_light(exe, name, year):
    rng = np.random.default_rng(round(year * 4))
    for hour in (0.02, 0.24, 0.5, 0.77):
        s = Scene(name, int(rng.integers(0, 1 << 24)), year, hour)
        s.step(n=int(rng.integers(1, 30)))
        s.frame(int(rng.integers(0, 257)), inks=True)
        check(exe, s)


@pytest.mark.parametrize("name", NAMES)
def test_every_pixel_is_the_rules_in_rain_and_snow(exe, name):
    rng = np.random.default_rng(3)
    s = Scene(name, 77, 0.6, 0.3)
    s.step(n=20)
    for rain, warmth, snow, wind in (
        (1.0, 0.6, 0, 1.0), (0.75, 0.1, 0.3, -1.0), (0.5, 0.35, rng.random(eco.COLS), 0.3), (0.0, 0.2, 1.0, 0.0),
    ):  # fmt: skip
        weather(s, rain, warmth, snow, wind)
        s.frame(int(rng.integers(0, 257)), inks=True)
    s.w.t[:] += eco.DAY // 2 + 40  # and the same snow and lake at another hour
    s.shown()
    s.frame(inks=True)
    check(exe, s)


@pytest.mark.parametrize("name", NAMES)
def test_every_pixel_is_the_rules_with_plants_of_every_age_and_kind(exe, name):
    rng = np.random.default_rng(11)
    s = Scene(name, 1234, 0.3, 0.6)
    for lake in (None, 330, 420):
        c = s.w.column[0]
        c[:, eco.KIND] = rng.integers(0, 5, eco.COLS)
        c[:, eco.GROWTH] = rng.random(eco.COLS)
        c[:, eco.HEALTH] = rng.random(eco.COLS)
        c[:, eco.MOIST] = rng.random(eco.COLS)
        c[:, eco.SNOW] = rng.random(eco.COLS) * (lake != 330)
        if lake:
            s.w.water[:] = lake
        s.w.t[:] += 300
        s.shown()
        s.frame(inks=True)
    check(exe, s)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind", [garden_world.BUSH, garden_world.TREE])
def test_every_pixel_of_a_shape_is_the_rules_at_every_height(exe, name, kind):
    """One plant in eight columns, from a sprout to full grown, lit from either side, well, wilting and under snow: every part of a
    world's tree and shrub in each of its inks (a fir's fronds are painted with its second)."""
    s = Scene(name, 4321, 0.5, 0.35)
    at = np.arange(4, eco.COLS, 8)
    for k in range(12):
        c = s.w.column[0]
        c[:] = 0
        c[at + k % 3, eco.KIND] = kind
        c[at + k % 3, eco.GROWTH] = (np.arange(len(at)) * 12 + k) / (12 * len(at) - 1)
        c[:, eco.HEALTH] = 0.1 if k % 4 == 3 else 0.9
        c[:, eco.SNOW] = 0.9 if k % 4 == 2 else 0
        s.w.t[0] = round((0.35 if k % 2 else 0.65) * eco.DAY) + eco.DAY * (k % eco.YEAR_DAYS)
        s.shown()
        s.frame(inks=True)
    check(exe, s)


@pytest.mark.parametrize("name", NAMES)
def test_every_pixel_of_the_far_land_is_the_rules_through_a_day(exe, name):
    """The sun or the moon from one side to the other, dry and white: the light on the massif, its haze, the swells before and behind."""
    for seed in (1, 60_000):
        s = Scene(name, seed, 0.5, 0.0)
        for k in range(10):
            s.w.t[0] = k * eco.DAY // 10
            weather(s, rain=0.0, snow=(k % 3) / 2)
            s.frame(inks=True)
        check(exe, s)


@pytest.mark.parametrize("name", NAMES)
def test_every_pixel_is_the_rules_whatever_the_animals_do(exe, name):
    """Every slot in turn standing, eating, lying, stalking, leaping, caught, walking and running, at the view's edges too."""
    rng = np.random.default_rng(7)
    s = Scene(name, 9, 0.5, 0.4)
    acts = range(gait.STAND, gait.GONE + 1)
    for _ in range(6):
        cast = []
        for _k in range(eco.SLOTS):
            act = int(rng.choice(acts))
            v = int(rng.integers(-gait.MOST, gait.MOST + 1)) if act in (gait.STAND, gait.CROUCH, gait.STRIKE) and rng.random() < 0.7 else 0  # fmt: skip
            x = int(rng.integers(-60 * gait.U, (landscape.W + 60) * gait.U))
            cast.append(gait.Walker(x, v, int(rng.integers(0, 60)), bool(v < 0 or (v == 0 and rng.random() < 0.5)), bool(rng.random() < 0.5), act, int(rng.integers(0, 8))))  # fmt: skip
        s.put(cast)
        s.frame(int(rng.integers(0, 257)), inks=True)
    check(exe, s)


# ---------------------------------------------------------------- frame after frame on one display


@pytest.mark.parametrize("name", NAMES)
def test_a_world_that_steps_shows_the_rules_screen_in_every_frame(exe, name):
    """Buttons pressed, sprouts flying in, animals called, fleeing and caught, three or four frames a step."""
    rng = np.random.default_rng(5)
    s = Scene(name, 41, 0.45, 0.2)
    for press in (0, SEED, 0, CALL, RAIN, SUN, 0):
        for _ in range(8):
            s.step(press)
            for phase in sorted(rng.integers(0, 257, int(rng.integers(3, 5)))):
                s.frame(int(phase))
    seen = check(exe, s)
    after = seen["drawn"][1:]
    print(
        name,
        "cells drawn a frame: mean",
        np.mean(after),
        "of which had to be",
        np.mean(seen["needed"][1:]),
    )
    assert np.sum(after) < 1.5 * np.sum(seen["needed"][1:])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("warmth", [0.1, 0.7])
def test_what_falls_and_dusk_and_dawn_show_the_rules_screen(exe, name, warmth):
    s = Scene(name, 3, 0.9, 0.7)
    for k in range(24):
        s.w.t[:] += 45  # through the night in long strides
        s.w.rain[:], s.w.warmth[:] = (0.95, warmth) if k % 8 < 6 else (0.3, warmth)
        s.w.column[0, :, eco.SNOW] = np.clip(k / 24 + np.sin(np.arange(eco.COLS) / 9) / 3, 0, 1)
        s.step()
        s.frame(80)
        s.frame(200)
    check(exe, s)


def test_another_world_on_the_same_display(exe):
    """A held SEED: the next biome where the last one was, every cell of it drawn again."""
    a, b = Scene("mountain", 8), Scene("island", 9)
    a.frame()
    b.frame()
    # a new world without an empty display: program.c has every cell drawn again (picture_again)
    a.commands += [["X"] if c == ["R"] else c for c in b.commands]
    a.want += b.want
    check(exe, a)


def test_a_catch_is_the_rules(exe):
    """Hunters and prey side by side, prey caught in turn: the leap, the puff, the hunter lying after."""
    s = Scene("mountain", 6)
    c = s.w.creature[0]
    c[:] = 0
    for k in range(eco.SLOTS):
        hunter = k % 2
        c[k, [eco.ALIVE, eco.WHO, eco.X, eco.DIR, eco.ENERGY, eco.AGE, eco.MODE]] = [
            1, eco.HUNTER if hunter else (eco.SMALL if k % 4 else eco.LARGE), 60 + 55 * k, 1 - 2 * (k % 3 == 0), 0.9 if k % 5 else 0.4, 40, eco.HUNT if hunter else eco.FLEE,
        ]  # fmt: skip
    s.shown()
    for turn in range(40):
        prey = c[:, eco.WHO] != eco.HUNTER
        c[:, eco.X] += np.where(prey, 6, 8) * c[:, eco.DIR] * (c[:, eco.ALIVE] > 0)
        c[:, eco.X] = np.clip(c[:, eco.X], 20, 940)
        c[(c[:, eco.MODE] == eco.CAUGHT) | (c[:, eco.ALIVE] == 0)] = 0
        if turn % 5 == 2:
            k = turn % eco.SLOTS & ~1
            if c[k, eco.ALIVE]:
                c[k, eco.MODE] = eco.CAUGHT
        if turn % 9 == 8:
            c[1::2, eco.MODE] = eco.GRAZE
        elif turn % 9 == 0:
            c[1::2, eco.MODE] = eco.HUNT
        s.shown()
        s.frame(40 * turn % 257)
    acts = {w.act for kind, *rest in s.want if kind == "walkers" for w in rest[0]}
    assert {gait.STRIKE, gait.PUFF, gait.LIE, gait.CROUCH} <= acts
    check(exe, s)


@pytest.mark.parametrize("name", NAMES)
def test_the_animals_move_as_the_rules(exe, name):
    """The walkers alone, step after step under every button."""
    s = Scene(name, 21, 0.4, 0.3)
    for press in (0, CALL, 0, RAIN, 0, SUN, CALL, 0):
        s.step(press, 60)
    check(exe, s)


# ---------------------------------------------------------------- the tables and the plan


def test_every_world_is_a_row_of_the_same_numbers():
    at, lists, n = tables.layout()
    assert tables.NAMES == tuple(atlas.WORLDS)
    for w in tables.WORLDS:
        row = tables.art(w)
        assert len(row) == n
        assert (
            row[at["PARTS"] - 1]
            == sum(len(s.parts) for s in tables._shapes(w))
            <= lists["PARTS"][0]
        )


def test_a_shape_stays_in_the_box_the_chip_looks_in():
    """Every shape at every height: its pixels are within the box its row gives."""
    for w in tables.WORLDS:
        for s in tables._shapes(w):
            *_, reach, up, down = tables._shape(w, s)
            for h in range(max(4, s.least * 3 // 4), s.least + s.grows + 1, 3):
                out = np.full((landscape.H, landscape.W), -1)
                worlds.paint(out, s, 240, 200, h, (0, 0, 0, 0), 100, 7, 1)
                y, x = np.nonzero(out >= 0)
                assert abs(x - 240).max() <= (reach * h >> 8) + 3
                assert 200 - y.min() <= (up * h >> 8) + 3
                assert y.max() - 200 <= ((down * h >> 8) + 2 if down else 0)


def test_the_picture_keeps_out_of_the_models_ram():
    at = host.DISPLAY.regions
    step = plan.step_plan(at)
    for name, size in tables.AREAS:
        a = host.PLAN[name]
        assert a.size == size and at.work.at <= a.at and a.end <= at.work.end
        assert all(a.end <= b.at or b.end <= a.at for b in step.values())
    assert host.PLAN["gait"].size == gait.BYTES * eco.SLOTS
