"""The layers of a landscape that every world shares, in integers, at 480 x 270 art pixels (the monitor's overlay at zoom 4):
the sky with its stars, sun or moon, the far land, the forests, the water's movement, the ground's line, where the plants
stand, the small plants, seeds in the air, the near grass and what falls. tiles.worlds puts a world's picture together from
these; tiles/c: landscape_*.h, worlds_back.c and worlds_front.c are the same in C, bit for bit.

Every art pixel gets an ink: a named shade (a sky band, lit rock, a pine, water showing the sky...). What an ink looks like
at a moment is the palette's business (tiles.light, tiles.canvas), so day and night cost no redrawing. A layer is given the
picture's px (x, y) and answers their inks over those before it, or draws into the picture (out).

What changes comes from the state, through a View; the mountains and forests are the land's scenery, fixed by its seed.
Arithmetic: ints only, shifts floor (as the C's arithmetic shifts do), division only of numbers >= 0.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from . import garden
from .garden import hash3

W, H = 480, 270
CW, CH = 12, 18
COLS, ROWS = W // CW, H // CH  # 40 x 15 cells
WATER = 150  # the far lake's surface (art px from the top)
SHORE = 3  # rows of far shore above it
HORIZON, SUN_ARC = 124, 96  # the sun's row on the horizon, and how far above it stands at noon
STARS = 126  # rows of sky that hold stars
MEADOW = 38  # px the state's ground and lake lie higher than their share of the picture: a deeper meadow in front
HALO_IN = 225  # the sun's halo has an inner ring: how far it reaches, 100ths of its radius squared (View.halo: the outer)
FLICKER_MS = 66  # a flicker of the palette: its shimmer and twinkle
GLIDE_ONE = 256  # the parts of the way from one step of the world to the next (View.phase)
# The meadow's depth: how far in front of the ground line each lane's feet stand. A plant's lane is its column's (a tree
# stands at the back, where it hides nothing), an animal's its slot's to begin with.
LANES = (3, 22, 44)
Q = 24  # the state's fixed point
ONE = 1 << Q

INKS = (
    "SKY0", "SKY1", "SKY2", "SKY3", "SKY4", "SKY5", "SKY6",
    "SUN", "GLOW1", "GLOW2", "MOON_SHADE", "STAR_A", "STAR_B",
    "CLOUD_LIT", "STORM_LIT",
    "FAR_RANGE", "ROCK_LIT", "ROCK_DARK", "ROCK_GULLY", "SNOW_LIT", "SNOW_DARK", "ROCK_LIT_H", "ROCK_DARK_H", "HAZE",
    "FOREST_FAR", "FOREST_MID", "PINE", "PINE_RIM", "TRUNK", "GRASS_FAR",
    "WATER_SKY", "WATER_ROCK", "WATER_DARK", "WATER_GLINT", "WATER_STREAK",
    "GRASS", "GRASS_LIT", "GRASS_DARK", "DRY",
    "LEAF", "LEAF_DARK", "WILT", "BLOOM_RED", "BLOOM_GOLD", "BLOOM_CORE", "BERRY",
    "FUR", "FUR_DARK", "BIRD", "RAIN", "WHITE",
)  # fmt: skip
I = {n: k for k, n in enumerate(INKS)}
NINKS = len(INKS)
SKY_BANDS = 7

BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.int64)


def noise(seed, layer, u, p):
    """Value noise in 0..255 along u >= 0 (an int), a new value every 2**p, linear between: the land's own."""
    u = np.asarray(u, np.int64)
    i, f = u >> p, u & ((1 << p) - 1)
    a, b = hash3(seed, layer, i) >> 24, hash3(seed, layer, i + 1) >> 24
    return a + (((b - a) * f) >> p)


# a sine over 256 steps a turn at 2**8 (what sways and ripples; the sun follows View.clock)
SIN256 = np.array([round(np.sin(2 * np.pi * k / 256) * 256) for k in range(256)], np.int64)


def sin256(k):
    return SIN256[np.asarray(k, np.int64) & 255]


# layers of the land's noise
L_RIDGE, L_RIDGE2, L_FAR, L_GULLY, L_BAND, L_SNOW, L_SNOW2, L_HAZE = range(1, 9)
L_TREES_FAR, L_TREES_MID, L_STAR, L_STREAK, L_CLUMP, L_BLADE = range(9, 15)
L_RAIN, L_JAG, L_LANE, L_SEED, L_DRY, L_EDGE = range(16, 22)
OFF = 4096  # keeps noise arguments positive
BASE = 138  # the massif's foot (art px)
HAZE_TOP, HAZED, HAZE_FULL = (
    98,
    22,
    33,
)  # haze: the row it starts from, the rows under it where rock pales and is lost
# the two forest lines: their foot, the least height and its spread, the spacing
FOREST_FAR, FOREST_MID = (140, 7, 8, 6), (148, 10, 12, 9)


@dataclass(frozen=True)
class Land:
    """The land's scenery: its seed, and its peaks (x, top y, half width)."""

    seed: int
    peaks: tuple[tuple[int, int, int], ...]


class View(Protocol):
    """What the layers read of a moment of a world (tiles.worlds.View is one)."""

    land: Land
    t: int  # the world's steps
    # the ms since each column's plant sprouted, LANDED once it has long stood (None: all have), so that a sprout's seed is
    # seen to fly there first (flight)
    sprouted: np.ndarray | None

    @property
    def rain(self) -> int:
        """Q24."""

    @property
    def wind(self) -> int:
        """Half of it, Q24."""

    def clock(self) -> tuple[int, int]:
        """The day's sine and cosine at 2**14, from midnight."""

    def halo(self) -> int:
        """How far the sun's or the moon's halo reaches, 100ths of its radius squared."""

    def ground(self) -> np.ndarray:
        """Each column's ground (art px)."""

    def pond(self) -> int:
        """The state's lake's surface (art px)."""

    def moisture(self) -> np.ndarray:
        """Each column's, Q24."""

    def plant(self, c: int) -> tuple[int, int, int, int]:
        """Column c's plant: its kind, growth and health (Q24), and which bloom."""


def sun(v: View):
    """(x, y, radius, the moon, above the horizon) from the clock: the sun by day, the moon by night."""
    s, c = v.clock()
    up = -c  # the sun's height, 2**14
    if up > -1311:  # above -0.08: the sun
        return 240 - ((202 * s) >> 14), HORIZON - ((SUN_ARC * up) >> 14), 16, False, up > 0
    return 240 + ((202 * s) >> 14), HORIZON + ((SUN_ARC * up) >> 14), 12, True, True


def daylight(v: View) -> int:
    """0 at midnight to 2**14 at noon, held at both ends for a while."""
    c = v.clock()[1]
    return int(np.clip(8192 - ((6 * c * 6554) >> 16), 0, 1 << 14))


def cone(x, y, cx, base, h, seed, jag_layer):
    """A pine of height h standing at (cx, base): (inside, its left edge, trunk)."""
    top = base - h
    inv = 65536 // max(h, 1)
    dy = y - top
    rq = (dy * inv) >> 8  # 0..256 down the tree
    tiers = max(5, h // 10)
    t = (rq * tiers) & 255
    hw16 = (h * 56) >> 4  # 0.22 h at 2**-4 px
    width = (((hw16 * (20 + ((236 * rq) >> 8))) >> 8) * (128 + (t >> 1))) >> 8
    jag = np.where(rq > 13, ((hash3(seed, jag_layer, y + OFF) >> 30).astype(np.int64) - 1) * 16, 0)
    width = width + jag
    dx16 = np.abs(x - cx) * 16
    inside = (dy >= 0) & (y <= base) & (dx16 <= width + 4)
    edge = inside & (x < cx) & ((np.abs(x - cx) + 1) * 16 > width + 4)
    tw = max(1, h // 40)
    trunk = (y > base) & (y <= base + ((h * 15) >> 8)) & (np.abs(x - cx) <= tw)
    return inside, edge, trunk


def treeline(seed, layer, x, y, base, hmin, hspan, spacing):
    """Rows of small pines: a cone in each slot of the given spacing, height hmin..hmin+hspan; the nearest slots."""
    out = np.zeros(np.broadcast(x, y).shape, bool)
    for d in (-1, 0, 1):
        k = (x + OFF) // spacing + d  # x + OFF > 0
        hh = hmin + ((hash3(seed, layer, k) >> 24).astype(np.int64) * hspan >> 8)
        cx = k * spacing - OFF + (spacing >> 1)
        r = y - (base - hh)
        width = (r * 11) >> 4
        tier = (r & 3) < 2
        out |= (r >= 0) & (np.abs(x - cx) * 2 <= width + tier)
    return out


# 7 bands over the sky, SKY_STEP / 1024 of a band a row; from SKY_DITHER rows into one the next shows through
SKY_STEP, SKY_DITHER = 47, 16


def band_start(band):
    return (band * 1024 + SKY_STEP - 1) // SKY_STEP


def sky(v: View, x, y):
    band = np.minimum(SKY_BANDS - 1, (y * SKY_STEP) >> 10)
    f = y - band_start(band)
    nxt = (
        (band < SKY_BANDS - 1)
        & (f >= SKY_DITHER)
        & (BAYER4[y & 3, x & 3] < (f - SKY_DITHER + 1) * 4)
    )
    return I["SKY0"] + band + nxt


def heavens(v: View, x, y):
    """Sky, stars, sun or moon."""
    seed = v.land.seed
    out = sky(v, x, y)
    if (
        daylight(v) < 4000
    ):  # stars by night only (an ink of their own: by day they would show as spots)
        hs = hash3(seed, L_STAR, (y << 9) + x)
        star = (y < STARS) & ((hs & 1023) < 5)
        out = np.where(star, np.where(hs >> 31, I["STAR_A"], I["STAR_B"]), out)
    sx, sy, r, moon, _ = sun(v)
    d2 = (x - sx) ** 2 + (y - sy) ** 2
    sky_area = y < WATER
    halo = v.halo()
    out = np.where(sky_area & (d2 < (r * r * halo) // 100), I["GLOW2"], out)
    out = np.where(sky_area & (d2 < (r * r * min(halo, HALO_IN)) // 100), I["GLOW1"], out)
    out = np.where(d2 < r * r, I["SUN"], out)
    if moon:
        lit = ((x - sx - (r * 7 >> 4)) ** 2 + (y - sy + (r >> 2)) ** 2) < (r * r * 9) // 10
        out = np.where((d2 < r * r) & ~lit, I["MOON_SHADE"], out)
    return out


@dataclass(frozen=True)
class Swell:
    """A low line of far land: from `high` px over its foot down, a new height every 2**p px."""

    layer: int
    foot: int
    high: int
    p: int
    ink: str


FAR_RANGE = Swell(L_FAR, STARS, 18, 6, "FAR_RANGE")


def swell(seed: int, out, x, y, s: Swell):
    top = s.foot - ((s.high * noise(seed, s.layer, x + OFF, s.p)) >> 8)
    return np.where(y > top, I[s.ink], out)


# the lines of trees on the far shore, each its noise, its trees, the row it ends at, its ink
FORESTS = (
    (L_TREES_FAR, FOREST_FAR, WATER, "FOREST_FAR"),
    (L_TREES_MID, FOREST_MID, WATER - SHORE, "FOREST_MID"),
)


def forests(seed: int, out, x, y, lines):
    for layer, (base, hmin, hspan, spacing), end, ink in lines:
        trees = treeline(seed, layer, x, y, base, hmin, hspan, spacing)
        out = np.where(trees & (y < end), I[ink], out)
    return out


def puffs(x, y, cx, cy, s, those):
    """Whether a px is in a cloud of size s at (cx, cy): its puffs' flat discs."""
    inside = np.zeros(np.broadcast(x, y).shape, bool)
    for ox, oy, rr in those:
        rx, ry, rad = cx + ((ox * s) >> 4), cy + ((oy * s) >> 4), max(2, (rr * s) >> 4)
        inside |= ((x - rx) ** 2 + ((y - ry) ** 2) * 4) < rad * rad
    return inside


@dataclass(frozen=True)
class Mark:
    """What a far land's faces carry: noise along (its slope, the depth under its crest, the picture's rows), each times its
    share, a new value every 2**p, shows an ink where it passes `over` (and `fade` more a row down), one ink on the lit
    side and one on the shaded; None leaves the face as it was."""

    layer: int
    slope: int
    depth: int
    row: int
    p: int
    over: int
    lit: str | None
    dark: str | None
    fade: int = 0


@dataclass(frozen=True)
class Far:
    """A far land: how its peaks fall, what its faces carry, its snow and its haze. The peaks themselves are the Land's."""

    # how far a peak has fallen to the foot at how far out, both in 32nds (of its height, of its half width), by lines between
    fall: tuple[tuple[int, int], ...] = ((0, 0), (32, 32))
    foot: int = BASE
    rough: tuple[int, int] = (6, 8)  # the crest's fine and broad unevenness, away from the summit
    shear: int = 14  # 16ths of a px the faces' marks lean a row down
    turn: int = 0  # 32nds of the half width past the summit the light still reaches
    wander: int = 0  # px the edge of the light wanders by the row
    marks: tuple[Mark, ...] = ()
    cap: tuple[int, int, int] = (
        0,
        0,
        255,
    )  # snow: how deep (256ths of the height), by noise so much more, bare under
    haze: tuple[int, int, int] = (
        H,
        H,
        H,
    )  # its first row, the rows on where rock pales and is lost


ALPS = Far(
    marks=(
        Mark(L_GULLY, 16, 0, 0, 6, 158, "ROCK_GULLY", None),
        Mark(L_BAND, 8, 3, 0, 8, 178, None, "ROCK_LIT_H"),
    ),
    cap=(60, 70, 64),
    haze=(HAZE_TOP, HAZED, HAZE_FULL),
)


def fallen(far: Far, height: int, d, w: int):
    """How far under its summit a peak's crest is d px out."""
    out = np.zeros(np.shape(d), np.int64)
    for (a, r), (b, q) in zip(far.fall, far.fall[1:], strict=False):
        along = np.clip(32 * d - a * w, 0, (b - a) * w)
        rise = (height * (r * (b - a) * w + (q - r) * along)) // (32 * (b - a) * w)
        out = np.where(32 * d >= a * w, rise, out)
    return out


def slope(land: Land, k: int, x, far: Far):
    """Peak k's own top row over each px."""
    fine, broad = far.rough
    px, py, w = land.peaks[k]
    d = np.abs(x - px)
    top = py + fallen(far, far.foot - py, d, w)
    near = (np.minimum(d * 3, w) << 8) // w  # 0..256: ridge detail grows away from the summit
    top += ((noise(land.seed, L_RIDGE, x * 16 + OFF * 16 + 999 * k, 7) - 128) * fine * near) >> 16  # fmt: skip
    top += ((noise(land.seed, L_RIDGE2, x * 16 + OFF * 16 + 777 * k, 8) - 128) * broad * near) >> 16  # fmt: skip
    return top


def faces(land: Land, out, x, y, sx, far: Far, cap: tuple[int, int, int], tops, owner):
    """The far land's faces, each px that of the peak `owner`, whose own top row there is `tops`."""
    seed = land.seed
    pk, pt, pw = (np.array([p[i] for p in land.peaks])[owner] for i in range(3))
    left = x < pk
    past = np.where(sx < 240, x - pk, pk - 1 - x)  # px beyond the summit from the sun
    lit = past < ((pw * far.turn) >> 5) + (((noise(seed, L_EDGE, y * 16, 6) - 128) * far.wander) >> 7)  # fmt: skip
    depth = y - tops
    u = np.where(left, x + ((depth * far.shear) >> 4), x - ((depth * far.shear) >> 4)) + OFF
    ink = np.where(lit, I["ROCK_LIT"], I["ROCK_DARK"])
    for m in far.marks:
        at = np.maximum(u * m.slope + depth * m.depth + y * m.row, 0)
        marked = noise(seed, m.layer, at, m.p) > m.over + depth * m.fade
        for side, name in ((lit, m.lit), (~lit, m.dark)):
            if name:
                ink = np.where(marked & side, I[name], ink)
    deep, more, bare = cap
    snow = (depth * 256 < (BASE - pt) * (deep + ((noise(seed, L_SNOW, u * 16, 7) * more) >> 8))) & (
        noise(seed, L_SNOW2, u * 16, 6) > bare
    )
    ink = np.where(snow, np.where(lit, I["SNOW_LIT"], I["SNOW_DARK"]), ink)
    top, pales, lost = far.haze
    hz = y - top + ((noise(seed, L_HAZE, x + OFF, 5) * 10) >> 8)
    hazed = np.where(lit, I["ROCK_LIT_H"], I["ROCK_DARK_H"])
    ink = np.where((hz >= pales) & ~snow, hazed, ink)
    ink = np.where(hz >= lost, I["HAZE"], ink)
    return np.where(depth >= 0, ink, out)


def _reflect(n):
    if n.startswith(("SKY", "CLOUD", "STORM")) or n in (
        "GLOW1",
        "GLOW2",
        "STAR_A",
        "STAR_B",
        "MOON_SHADE",
    ):
        return "WATER_SKY"
    if n == "SUN":
        return "WATER_GLINT"
    if n.startswith(("ROCK", "SNOW", "FAR", "HAZE")):
        return "WATER_ROCK"
    return "WATER_DARK"


REFLECT = np.array([I[_reflect(n)] for n in INKS], np.int64)  # what each ink becomes on the water


LAKE_BEAT = 2  # steps between two moves of a row of the water


def lake_clock(v: View, y):
    """The water's time on row y: it moves every LAKE_BEAT steps, the canvas's rows of cells in turn, so a step draws
    only its share of the water again."""
    return (v.t + np.asarray(y) // CH) // LAKE_BEAT


def ripple(v: View, dy, y):
    """The water's sideways shift, in px, of the picture's row y, dy rows below the water's surface."""
    amp = np.clip((np.asarray(dy) * 4) // 18, 1, 9)  # quarter px
    return (sin256(np.asarray(dy) * 37 + lake_clock(v, y) * 11) * amp) >> 10


def reflection(v: View, above, x, y, reflect):
    """What the lake shows of what stands above it, each ink as the water has it (reflect); and its streaks."""
    dy = np.maximum(y - WATER, 0)
    clock = lake_clock(v, y)
    rx = np.clip(x + ripple(v, dy, y), 0, W - 1)
    ry = np.clip(2 * WATER - 1 - y - (dy >> 2), 0, WATER - 1)
    streak = ((hash3(v.land.seed, L_STREAK, (((x + clock) >> 2) << 9) + y) >> 24) > 236) & (
        (y & 1) == 0
    )
    return reflect[above[ry, rx]], streak


def ground_line(v: View, x):
    """The state's ground line under each px (art px), between the columns' centres."""
    g = v.ground()
    xc = np.maximum(np.asarray(x) - 3, 0)
    c0 = np.minimum(xc // 6, 79)
    c1 = np.minimum(c0 + 1, 79)
    f = xc - 6 * c0
    return g[c0] + (((g[c1] - g[c0]) * f * 171) >> 10)


# The meadow's and the near grass's textures repeat on the cell grid, every TEX_W x TEX_H pixels (2 x 2 cells), and the
# moisture that sets the dry grass counts in MOIST_STEP steps: a meadow cell's pattern is then one of a few. With textures at
# absolute positions nearly every meadow cell was a glyph of its own.
TEX_W, TEX_H = 2 * CW, 2 * CH
MOIST_STEP = 64


def moisture(v: View) -> np.ndarray:
    """Each column's moisture for the dry grass, 0..256 in MOIST_STEP steps."""
    return ((np.maximum(v.moisture(), 0) >> 16) // MOIST_STEP) * MOIST_STEP


# A sprout is seen to arrive: its seed comes down the wind to where the plant will stand, SEED_FLIGHT ms in the air after
# a wait of its column's, and the plant shows once the seed has landed.
SEED_FLIGHT, SEED_WAIT = 1024, 20  # ms; the wait is 0-7 of the second
SEED_FAR, SEED_HIGH = 150, 110  # px it starts from its place, upwind and up
LANDED = 0xFFFF


def flight(v: View, c: int) -> int:
    """How far column c's seed has come, 0..256 (256: landed), or -1 while it waits."""
    if v.sprouted is None or v.sprouted[c] >= LANDED:
        return 256
    since = int(v.sprouted[c]) - int(hash3(v.land.seed, L_SEED, c) >> 29) * SEED_WAIT
    return -1 if since < 0 else min(256, (since * 256) // SEED_FLIGHT)


def plant_place(v: View, c: int):
    """(x, the row it stands on, its lane) of column c's plant, or None: no plant, or its ground is under the lake."""
    kind = v.plant(c)[0]
    x0 = 6 * c + 3
    ground = int(ground_line(v, np.array([x0]))[0])
    if kind == 0 or ground > v.pond():
        return None
    lane = 0 if kind == garden.TREE else (int(hash3(v.land.seed, L_LANE, c) >> 24) * 3) >> 8
    return x0, ground + LANES[lane], lane


WILTS = (ONE * 2) // 5  # under this health a plant is seen to wilt


def grass(out, x, y, x0, base, g12, leaf):
    """A tuft of three blades, as tall as it has grown (g12, 0..4096)."""
    k = base - y  # rows above the ground
    h = 4 + ((g12 * 12) >> 12)
    for dx, hh, lean in ((-2, h - 1, -1), (0, h, 0), (2, h - 2, 1)):
        out[(k >= 0) & (k < max(1, hh)) & (x == x0 + dx + ((lean * k) >> 2))] = leaf


def flower(out, x, y, x0, base, g12, leaf, dark, bloom):
    """Three stems, with the bloom's ink at their heads (None: not in bloom)."""
    k = base - y
    h = 5 + ((g12 * 12) >> 12)
    for dx, less in FLOWER_HEADS:
        hh = h - less
        out[(x == x0 + dx) & (k >= 0) & (k < hh)] = dark
        if bloom is not None:
            out[(np.abs(x - x0 - dx) + np.abs(k - hh)) == 1] = bloom
        out[(x == x0 + dx) & (k == hh)] = leaf if bloom is None else I["BLOOM_CORE"]


FLOWER_HEADS = ((-3, 3), (0, 0), (4, 2))  # a flower's stems: their place and how much shorter

HOP = (0, 2, 4, 5, 5, 4, 2, 0)  # a hop over a step's eight parts
FLOCK = (
    (0, 0),
    (-16, 8),
    (-16, -8),
)  # a bird slot is a small flock: each bird's place behind the first


SPRITES = 40  # drawn at once at most: past it the last ones (seeds, before any animal) wait
LANE_BIRDS, LANE_AIR = (
    len(LANES),
    len(LANES) + 1,
)  # behind every lane of the meadow, and in front of them


@dataclass(frozen=True)
class Sprite:
    """One thing that moves: its pose at (x0, y0), in its lane of the meadow, LANE_BIRDS or LANE_AIR."""

    pose: int
    lane: int
    x0: int
    y0: int
    flip: bool = False


def stamp(out, rows, s: Sprite, inks) -> None:
    """Draws a pose's rows where a sprite is, its x, o and w in these inks."""
    inks = dict(zip("xow", inks, strict=True))
    for j, row in enumerate(rows):
        for i, ch in enumerate(row[::-1] if s.flip else row):
            x, y = s.x0 + i, s.y0 + j
            if ch != "." and 0 <= x < W and 0 <= y < H:
                out[y, x] = inks[ch]


def seeds(v: View, pose: int):
    """The seeds a press sends down the wind, in this pose, each to where its plant will stand."""
    side = -1 if v.wind >= 0 else 1  # they come down the wind
    for c in range(garden.COLS):
        u, place = flight(v, c), plant_place(v, c)
        if not 0 <= u < 256 or place is None:
            continue
        to_go = 256 - u
        far = (to_go * to_go) >> 8  # quick, then settling
        sway = (int(sin256(u * 3 + c * 40)) * 5 * to_go) >> 16
        x0, base, _ = place
        yield Sprite(
            pose,
            LANE_AIR,
            x0 - 6 + side * ((SEED_FAR * far) >> 8),
            base - 10 - ((SEED_HIGH * far) >> 8) + sway,
        )


NEAR_ROWS = 20  # rows the near grass's blades may reach: 4 + 9 + 5 at the most (near_grass)


def near_grass(v: View, out, x, y, blade: str, root: str):
    """Blades along the bottom, every other px, leaning with the state's wind and swaying with the world's steps (not
    the frame: between steps they stand still, so the chip draws them only when the world moves)."""
    lean = (v.wind >> 21) + (int(sin256(v.t * 5)) >> 7)
    k = H - 1 - y
    x0 = x - ((lean * k * k) >> 8)
    t0 = x0 % TEX_W  # the blades' heights repeat every TEX_W
    hb = (
        4
        + ((noise(v.land.seed, L_BLADE, (t0 + OFF) * 16, 7) * 10) >> 8)
        + ((noise(v.land.seed, L_BLADE + 1, (t0 + OFF) * 16, 4) * 6) >> 8)
    )
    m = ((x0 & 1) == 0) & (k < hb)
    out[m] = np.where(k < hb - 2, I[blade], I[root])[m]


RAIN_BEAT = 4  # steps a cell's streaks stay


def rain_part(v: View, out, x, y):
    """Slanting streaks, two or so in every wet cell. A cell's change places every RAIN_BEAT steps, each cell on a beat of
    its own, so rain is all over the picture while a step draws a quarter of it again."""
    if v.rain > FALLS:
        wet, across, down = falling(v, x, y)
        streak = ((x % CW + (y % CH) // 3 + across) % 6 == 0) & ((y % CH + down) % CH < 6)
        out[wet & streak] = I["RAIN"]


FALLS = (ONE * 9) // 20  # the rain from which it is seen to fall


def falling(v: View, x, y):
    """Whether each px's cell holds some of what falls, and how far it is shifted across and down there."""
    density = (((v.rain - FALLS) >> 16) * 120) // 141  # 0..120 over rain 0.45..1
    cell = (y // CH) * COLS + x // CW
    own = hash3(v.land.seed, L_RAIN, cell) >> 30
    h = hash3(v.land.seed + ((v.t + own) // RAIN_BEAT), L_RAIN, cell)
    return (h & 127) < density, (h >> 8) % 6, (h >> 16) % CH
