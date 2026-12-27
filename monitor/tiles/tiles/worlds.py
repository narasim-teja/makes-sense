"""The four worlds of the model (tiles.ecosystem) drawn at 480 x 270 art pixels: the rule the chip's C follows bit for bit, in integers.

One renderer. What a world looks like is a World, a row of tiles.atlas: its far land, its plants' shapes, its animals, its
colours by season; nothing here asks which world it is. The layers under it (the sky, the far land, the forests, the
ground's line, the small plants, the rain) are tiles.landscape's, with this module's inks added after its own.

Layers, back to front: sky, stars, sun or moon, the aurora, clouds (more and larger the more it rains), low far land, the
massif with its snow, dunes, forests, the shore, the lake with all that upside down; the ground, its snow by column, the
state's lake; flyers; then in LANES of depth the plants and the animals (tiles.gait has where, tiles.skins their poses);
seeds in the air, the trees that frame the view, near grass, and rain, or snow where it freezes.

The seasons, the light and the weather's grey are colours (colours): no pixel changes for them. The picture changes with the
world's step; between steps only what moves (sprites) and the colours do.
"""

from dataclasses import dataclass, field

import numpy as np

from . import ecomodel, gait, garden, landscape, light
from . import ecosystem as eco
from .ecointeger import SINE, Ints
from .landscape import CH, CW, ONE, Far, H, Land, Swell, W
from .skins import POSES, Skin

INKS = landscape.INKS + (
    "BIG", "BIG_DARK", "HUNTER", "HUNTER_DARK", "AURORA_LIT", "AURORA_DARK", "BARK", "LEAF_LIT",
)  # fmt: skip
I = {n: k for k, n in enumerate(INKS)}
NINKS = len(INKS)
# What each ink becomes on the water: tiles.landscape's, but for the sun, whose light there is its path (lake_part).
REFLECT = np.concatenate(
    [landscape.REFLECT, [I["AURORA_DARK"] if n.startswith("AURORA") else I["WATER_DARK"] for n in INKS[landscape.NINKS :]]]
)  # fmt: skip
REFLECT[I["SUN"]] = I["WATER_SKY"]
POSE_NAMES = tuple(POSES)
P = {n: k for k, n in enumerate(POSE_NAMES)}
POSE_ROWS = tuple(POSES.values())
L_PLACE, L_TWIG, L_DRIFT, L_AURORA, L_PATCH = range(
    22, 27
)  # this module's layers of the land's noise


# ---- plants: a shape is parts, in 256ths of its height from where it stands (x to the right, y up)

BODY, LIT, SECOND, WOOD = range(4)  # what a part is painted with


@dataclass(frozen=True)
class Cone:
    """A pine (landscape.cone)."""


@dataclass(frozen=True)
class Stem:
    """A trunk or a limb that goes up from y0 to y1, its middle at x + lean k + bow k^2 (k its height), w its half width, less by
    `taper` 256ths at the shape's top; lit along the side the light is on, dashed down its middle if ribbed."""

    x: int
    y0: int
    y1: int
    w: int
    lean: int = 0
    bow: int = 0
    taper: int = 0
    body: int = WOOD
    lit: int = WOOD
    ribbed: bool = False


@dataclass(frozen=True)
class Frond:
    """A limb or a leaf that goes out from (x, y), `reach` to the right (or left, under 0), rising and then dropping; w its half
    thickness at the root, less by `taper` at its tip; body below, lit above; its underside combed if `combed`."""

    x: int
    y: int
    reach: int
    rise: int
    drop: int
    w: int
    taper: int = 128
    body: int = BODY
    lit: int = LIT
    combed: bool = False


@dataclass(frozen=True)
class Blob:
    """A round of leaves, lit from above on the light's side; `specks` of 256 of the lit px have the second ink."""

    x: int
    y: int
    rx: int
    ry: int
    specks: int = 0


@dataclass(frozen=True)
class Shape:
    parts: tuple
    least: int  # px high as it sprouts
    grows: int  # and how much more, full grown


def paint(out, shape: Shape, cx: int, base: int, h: int, inks, sx: int, seed: int, flip: int = 1):
    """A shape h px high standing at (cx, base), in (body, lit, second, wood) inks."""
    y0, y1 = max(0, base - h - 4), min(H, base + h // 16 + 3)
    x0, x1 = max(0, cx - h - 4), min(W, cx + h + 5)
    if y0 >= y1 or x0 >= x1:
        return
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.int64)
    o = out[y0:y1, x0:x1]
    sunny = -1 if sx < cx else 1
    px = lambda a: (a * h) >> 8
    inv = 65536 // h
    for p in shape.parts:
        if isinstance(p, Cone):
            inside, edge, trunk = landscape.cone(x, y, cx, base, h, seed, landscape.L_JAG)
            o[inside] = inks[BODY]
            if sx < cx:
                o[edge] = inks[LIT]
            else:
                o[landscape.cone(2 * cx - x, y, cx, base, h, seed, landscape.L_JAG)[1]] = inks[LIT]
            o[trunk] = inks[WOOD]
        elif isinstance(p, Stem):
            k = base - y
            kq = np.maximum(k * inv, 0) >> 8
            mid = cx + ((flip * h * (p.x + ((p.lean * kq) >> 8) + ((p.bow * kq * kq) >> 16))) >> 8)
            w = (h * ((p.w * (65536 - p.taper * kq)) >> 8)) >> 16
            inside = (np.abs(x - mid) <= w) & (k >= px(p.y0)) & (k <= px(p.y1))
            inside &= (k < px(p.y1)) | (np.abs(x - mid) < np.maximum(w, 1))  # a rounded top
            o[inside] = inks[p.body]
            if p.lit != p.body:
                side = (x - mid) * sunny
                o[inside & (side >= w - (w >> 2)) & (w > 0)] = inks[p.lit]
                if p.ribbed:
                    o[inside & (x == mid) & (y % 5 < 3) & (w > 2)] = inks[p.lit]
        elif isinstance(p, Frond):
            side = flip if p.reach > 0 else -flip
            reach = max(1, px(abs(p.reach)))
            d = (x - cx - ((flip * p.x * h) >> 8)) * side
            u = (np.clip(d, 0, reach) << 8) // reach
            mid = base - px(p.y) - ((h * ((p.rise * u - ((p.drop * u * u) >> 8)) >> 8)) >> 8)
            w = ((h * p.w * (256 - ((p.taper * u) >> 8))) >> 16) + 1
            inside = (d >= 0) & (d <= reach) & (np.abs(y - mid) <= w)
            comb = ((x + y) & 3) != 0 if p.combed else True
            o[inside & ((y < mid) | comb)] = inks[p.body]
            if p.lit != p.body:
                o[inside & (y < mid)] = inks[p.lit]
        else:
            bx, by, rx, ry = cx + px(flip * p.x), base - px(p.y), max(2, px(p.rx)), max(1, px(p.ry))
            inside = ellipse(x, y, bx, by, rx, ry) & (y <= base)
            o[inside] = inks[BODY]
            lit = inside & ellipse(x, y, bx + sunny * (rx >> 2), by - ((ry * 9) >> 5), max(1, (rx * 3) >> 2), max(1, (ry * 5) >> 3))  # fmt: skip
            o[lit] = inks[LIT]
            if p.specks:
                spot = landscape.hash3(seed, L_TWIG, ((y >> 1) << 9) + (x >> 1)) >> 24
                o[lit & (spot < p.specks)] = inks[SECOND]


def ellipse(x, y, cx, cy, rx, ry):
    return ((x - cx) ** 2) * (ry * ry) + ((y - cy) ** 2) * (rx * rx) < rx * rx * ry * ry


# ---- a world


@dataclass(frozen=True)
class World:
    """All that makes one world's picture its own."""

    name: str
    peaks: tuple[
        tuple[int, int, int, int, int], ...
    ]  # x and by how much it varies, top and by how much, half width
    far: Far
    snowed: tuple[int, int, int]  # the far land's snow cap (Far.cap) when the ground is white
    behind: tuple[Swell, ...]  # low land behind the massif
    before: tuple[Swell, ...]  # and in front of it
    forests: tuple
    shore: int  # rows of far shore
    aurora: tuple[tuple[int, int, int, int, str], ...]  # curtains: top row, phase, sway, depth, ink
    turf: tuple[int, int, int, int]  # how its tufts lie (turf)
    blades: tuple[str, str]  # the near grass's inks
    tree: Shape
    wood: str  # its trunk's ink
    shrub: Shape
    berries: str  # what a grown shrub is specked with
    frame: tuple[tuple[Shape, int, int, int], ...]  # the trees that frame the view: x, foot, height
    skins: tuple[Skin, Skin, Skin, Skin]  # by species
    clear: int  # 256ths of the rain that is this world's fair weather: its sky shows what is over it, of what can be
    # NINKS x 4 x 3: an ink's colour at noon in winter, spring, summer and autumn, or (KIND 2) by light, whatever the season:
    # night, twilight, day, night rain
    colour: np.ndarray = field(repr=False, compare=False, default=None)

    def land(self, seed: int) -> Land:
        """Its scenery from a seed."""
        r = lambda k, span: (int(landscape.hash3(seed, L_PLACE, k) >> 24) * span) >> 8
        return Land(seed, tuple(
            (x + r(2 * k, dx), top + r(2 * k + 1, dt), w) for k, (x, dx, top, dt, w) in enumerate(self.peaks)
        ))  # fmt: skip


# ---- the colours

SCENE, LIVING, OWN = range(3)
_LIVING = ["TRUNK", "BIRD", "LEAF_LIT", "BLOOM_RED", "BLOOM_GOLD", "BLOOM_CORE", "BERRY", "FUR", "FUR_DARK", "WHITE", "BIG", "BIG_DARK", "HUNTER", "HUNTER_DARK", "BARK"]  # fmt: skip
_OWN = [
    "SUN",
    "GLOW1",
    "GLOW2",
    "MOON_SHADE",
    "STAR_A",
    "STAR_B",
    "CLOUD_LIT",
    "STORM_LIT",
    "SNOW_LIT",
    "SNOW_DARK",
    "WATER_SKY",
    "WATER_GLINT",
    "WATER_STREAK",
    "RAIN",
    "AURORA_LIT",
    "AURORA_DARK",
]
KIND = np.array(
    [OWN if n in _OWN or n.startswith("SKY") else LIVING if n in _LIVING else SCENE for n in INKS]
)
# night, twilight, day and night rain over a noon colour: times these 256ths, plus these; what lives keeps half its own
TINT = np.array(
    [
        [(64, 82, 122, 8, 12, 28), (189, 138, 169, 34, 12, 34), (256, 256, 256, 0, 0, 0), (60, 72, 78, 4, 8, 10)],
        [(120, 132, 164, 2, 3, 12), (222, 197, 212, 17, 6, 17), (256, 256, 256, 0, 0, 0), (110, 118, 122, 2, 4, 5)],
    ],
    np.int64,
)  # fmt: skip


def season(year: int) -> tuple[int, int, int]:
    """(this season, the next, how far to it, 0..256) at a turn of the year (2**16, midwinter at 0): each holds a quarter of the
    year's turn round its middle, and gives way to the next in between."""
    q, f = (year >> 14) & 3, year & 16383
    return q, (q + 1) & 3, max(0, min(256, (f - 4096) >> 5))


def keys(world: World, year: int) -> np.ndarray:
    """NINKS x 4 x 3: every ink by night, twilight, day and night rain (light.colours reads them in that order) at a turn of the year."""
    a, b, part = season(year)
    c = world.colour
    noon = c[:, a] + (((c[:, b] - c[:, a]) * part) >> 8)
    tint = TINT[np.minimum(KIND, LIVING)]  # NINKS x 4 x 6
    tinted = ((noon[:, None] * tint[..., :3]) >> 8) + tint[..., 3:]
    return np.where((KIND == OWN)[:, None, None], c, np.minimum(tinted, 255))


HALO = 300  # how far a clear day's halo reaches, 100ths of the disc's radius squared: in few of the cells a crest passes through
NIGHT = 4000  # the daylight under which the stars are out, and the aurora
SWAYS = 5  # the aurora's two inks lean to each other and back over 2**SWAYS flickers


def colours(v: "View") -> np.ndarray:
    """Every ink's colour in this frame."""
    out = light.colours(landscape.daylight(v), v.rain, v.frame, keys(v.world, v.year))
    k = v.frame & ((1 << SWAYS) - 1)
    lean = min(k, (1 << SWAYS) - k) << (8 - SWAYS)  # 0..128: half the way
    a, b = out[I["AURORA_LIT"]].copy(), out[I["AURORA_DARK"]].copy()
    out[I["AURORA_LIT"]] = a + (((b - a) * lean) >> 8)
    out[I["AURORA_DARK"]] = b + (((a - b) * lean) >> 8)
    return out


# ---- what a frame draws

STATE_PX = 17  # a place in the state (2**16 a px of 960 x 540) is this many bits over an art px


@dataclass
class View:
    """The world, its land, the state in the model's integers (ecointeger.Ints), the animals as the picture has them (gait, after this
    step), and the moment: the step count, the flicker count, how far between two steps (phase, 0..256), and the ms since
    each column's plant sprouted (landscape.View.sprouted)."""

    world: World
    land: Land
    glob: np.ndarray  # rain, wind, warmth (Q24), water (px at 2**16)
    grounds: np.ndarray  # px at 2**16
    columns: np.ndarray  # 80 x (moisture, kind, growth, health, snow), Q24 but the kind
    who: np.ndarray  # each slot's species
    cast: list[gait.Walker]
    day: int  # turns of 2**16
    year: int
    t: int
    frame: int = 0
    phase: int = landscape.GLIDE_ONE
    sprouted: np.ndarray | None = None

    @staticmethod
    def of(w: eco.Worlds, world: World, i: int = 0, cast=None, **moment) -> "View":
        """World i of these; cast: the Walkers after its last step (none: as if all had just been put there)."""
        s = Ints.of(ecomodel.State.of(w, np.zeros(len(w.t), int)))
        a = lambda x: x[i].numpy()
        if cast is None:
            cast = [
                gait.begin(k, b, world.skins[b.who]) for k, b in enumerate(beasts(a(s.creature)))
            ]
        day, year = (int(x) for x in s.turn[i])
        return View(world, world.land(int(w.seed[i]) & 0xFFFF), a(s.glob), a(s.ground), a(s.column), a(s.creature)[:, eco.WHO],
                    cast, day, year, int(w.t[i]), **moment)  # fmt: skip

    @property
    def rain(self) -> int:
        """What the picture shows of the state's, Q24: over the world's fair weather."""
        fair = self.world.clear
        over = max(0, int(self.glob[0]) - (fair << 16)) >> 8
        return over * ((256 << 8) // (256 - fair))

    @property
    def wind(self) -> int:
        return int(self.glob[1]) >> 1

    def clock(self) -> tuple[int, int]:
        return sine(self.day), sine(self.day + 16384)

    def halo(self) -> int:
        """Less in the rain, and never over a cloud: it ends where the nearest one begins, for a cell with the sun, its halo, a
        cloud and its shade would have no ink left for the sky."""
        sx, sy, r, *_ = landscape.sun(self)
        most = 100 + (((HALO - 100) * clearness(self)) >> 3)
        return max(100, min([most, *(apart(self, k, sx, sy) * 100 // (r * r) for k in range(CLOUDS))]))  # fmt: skip

    def ground(self) -> np.ndarray:
        return (self.grounds >> STATE_PX) - landscape.MEADOW

    def pond(self) -> int:
        return (int(self.glob[3]) >> STATE_PX) - landscape.MEADOW

    def moisture(self) -> np.ndarray:
        return self.columns[:, eco.MOIST]

    def plant(self, c: int) -> tuple[int, int, int, int]:
        """Its bloom is its column's: the state has none."""
        kind, growth, health = (int(a) for a in self.columns[c, 1:4])
        return kind, growth, health, int(landscape.hash3(self.land.seed, L_TWIG, c) >> 31)

    def white(self) -> int:
        """How much of the ground is under snow, 0..8."""
        return int((self.columns[:, eco.SNOW] >> 16).sum() // garden.COLS + 16) >> 5


def sine(turn: int) -> int:
    """ecointeger.sine of one turn."""
    k, part = (turn >> 4) & 4095, turn & 15
    a, b = int(SINE[k]), int(SINE[(k + 1) & 4095])
    return a + (((b - a) * part) >> 4)


def beasts(creatures: np.ndarray) -> list[gait.Beast]:
    """The state's creatures (ecointeger.Ints.creature) as tiles.gait reads them."""
    out = []
    edge = (eco.COVER << 16, (eco.W - eco.COVER) << 16)
    for c in creatures:
        alive, who, x, way, energy, age, mode = (int(a) for a in c)
        new = bool(alive) and age == 0
        out.append(gait.Beast(alive > 0, who, x >> (STATE_PX - 4), way < 0, energy > SATED, new, mode, new and who != eco.FLYER and x in edge))  # fmt: skip
    return out


SATED = round(eco.PEACE * ONE)
FROST = round(eco.FROST * ONE)


def inks(v: View) -> np.ndarray:
    """The ink of every art pixel (H x W)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.int64)
    w = v.world
    above = scenery(v, x, y)
    out = above.copy()
    gx = landscape.ground_line(v, x[0])[None, :] + 0 * y
    lake_part(v, out, above, x, y, gx)
    turf_part(v, out, x, y, gx)
    snow_part(v, out, x, y, gx)
    moving = sprites(v)

    def draw(lane):
        for s, names in moving:
            if s.lane == lane:
                landscape.stamp(out, POSE_ROWS[s.pose], s, [I[n] for n in names])

    draw(landscape.LANE_BIRDS)
    for lane in range(len(landscape.LANES)):
        plants(v, out, lane)
        draw(lane)
    draw(landscape.LANE_AIR)
    sx = landscape.sun(v)[0]
    for k, (shape, cx, base, h) in enumerate(w.frame):
        rim = I["SNOW_LIT"] if snowy(v, min(79, cx // 6)) else I["PINE_RIM"]
        paint(out, shape, cx, base, h, (I["PINE"], rim, rim, I["TRUNK"]), sx, v.land.seed + 300 + k, -1 if cx < W // 2 else 1)  # fmt: skip
    blades = ("SNOW_DARK", "SNOW_DARK") if v.white() >= WHITE else w.blades
    landscape.near_grass(v, out, x, y, *blades)
    fall_part(v, out, x, y)
    return out


def scenery(v: View, x, y):
    """What the lake reflects."""
    w, seed = v.world, v.land.seed
    out = landscape.heavens(v, x, y)
    if landscape.daylight(v) < NIGHT:
        for top, phase, sway, deep, ink in w.aurora:
            out = curtain(seed, out, x, y, top, phase, sway, deep, ink)
    for k in range(CLOUDS):
        out = cloud(v, k, out, x, y)
    for s in w.behind:
        out = landscape.swell(seed, out, x, y, s)
    out = landscape.faces(v.land, out, x, y, landscape.sun(v)[0], w.far, cap(w, v.white()), *peaks(v.land, x, y, w.far))  # fmt: skip
    for s in w.before:
        out = landscape.swell(seed, out, x, y, s)
    out = landscape.forests(seed, out, x, y, w.forests)
    out = np.where((y >= landscape.WATER - w.shore) & (y < landscape.WATER), I["GRASS_FAR"], out)
    return out


def peaks(land: Land, x, y, far: Far):
    """Whose peak each px shows, and that peak's own top row there: the later ones in a world's row stand in front."""
    tops, owner = np.full(x.shape, 1 << 20, np.int64), np.zeros(x.shape, np.int64)
    for k in range(len(land.peaks)):
        top = landscape.slope(land, k, x, far)
        shows = y >= top
        tops, owner = np.where(shows, top, tops), np.where(shows, k, owner)
    return tops, owner


def cap(w: World, white: int) -> tuple[int, int, int]:
    """The far land's snow with the ground white to this degree (View.white)."""
    a, b, c = (p + (((q - p) * white) >> 3) for p, q in zip(w.far.cap, w.snowed, strict=True))
    return a, b, c


def curtain(seed: int, out, x, y, top, phase, sway, deep, ink):
    """An aurora's: it hangs from a line that sways, thinner down, in folds."""
    line = top + ((sway * landscape.sin256(((x * 256) // 300) + phase) + (sway >> 1) * landscape.sin256(((x * 256) // 118) + 2 * phase)) >> 8)  # fmt: skip
    dy = y - line
    fold = (
        landscape.noise(seed, L_AURORA, x * 16 + phase * 64, 6) * deep
    ) >> 8  # each fold its own length
    thin = np.where(dy > 0, (dy * 16) // np.maximum((deep >> 1) + fold, 1), 16)
    moon = np.isin(
        out, [I[n] for n in ("SUN", "MOON_SHADE", "GLOW1", "GLOW2")]
    )  # it hangs behind it and its halo
    return np.where((landscape.BAYER4[y & 3, x & 3] >= thin) & ~moon, I[ink], out)


CLOUDS = 5
PUFFS = ((-14, 3, 11), (0, 0, 16), (14, 2, 12), (6, -6, 11), (-6, -4, 10))
FLOOR = 5  # 16ths of its size under its middle a cloud's flat base is


def drifts(v: View, k: int) -> tuple[int, int, int]:
    """Cloud k's middle and size, 0 if there is none: it drifts, a px every few steps, and is as large as the rain makes it (none
    until the rain is k fifths of the way)."""
    s = min(44, max(0, (((v.rain >> 16) - 44 * k + 24) * 5) >> 3))
    h = int(landscape.hash3(v.land.seed, L_DRIFT, k))
    cx = ((h & 1023) + ((v.t * (2 + (k & 1))) >> 3) + k * 131) % (W + 160) - 80
    return cx, 26 + ((h >> 24) * 26 >> 8) + 8 * (k & 1), s if s >= 5 else 0


FAR_OFF = 1 << 14  # px squared: further than any halo reaches


def apart(v: View, k: int, x: int, y: int) -> int:
    """How far cloud k is from a px, squared: from the box of its nearest puff."""
    cx, cy, s = drifts(v, k)
    if not s:
        return FAR_OFF
    least = FAR_OFF
    for ox, oy, rr in PUFFS:
        rx, ry, rad = cx + ((ox * s) >> 4), cy + ((oy * s) >> 4), max(2, (rr * s) >> 4)
        dx = max(abs(x - rx) - rad, 0)
        low = min(ry + (rad >> 1), cy + ((s * FLOOR) >> 4) - 1)
        dy = max(ry - (rad >> 1) - y, y - low, 0)
        least = min(least, dx * dx + dy * dy)
    return least


def cloud(v: View, k: int, out, x, y):
    """In one ink: a shade under its puffs would show past its flat base at the two ends alone, a block of another colour in each,
    and before the sun a hole."""
    cx, cy, s = drifts(v, k)
    if not s:
        return out
    inside = landscape.puffs(x, y, cx, cy, s, PUFFS) & (y < cy + ((s * FLOOR) >> 4))
    return np.where(inside, I["STORM_LIT" if v.rain > ONE // 2 else "CLOUD_LIT"], out)


# ---- the lake and the turf

# The sun's path on the water: dashes on every other row, half as many at its sides as in its middle, fewer the further from the far
# shore, and none by the near one, so that it lies on the water behind what stands there. Streaks keep out of it: a cell of it has
# the water's own inks and one more.
PATH_DASHES, PATH_FADES = 224, 2  # of 256 at the far shore, and how many fewer a row nearer
PATH_ENDS = 4  # it ends over the last 2**4 rows of water before the ground
PATH_CLEAR = 6  # px either side of it without streaks


def clearness(v: View) -> int:
    """How much of the sun's light the rain's clouds let through, 0..8."""
    return 8 - min(8, (v.rain + (1 << 20)) >> 21)


def shine(v: View) -> int:
    """How much of it reaches the water."""
    return clearness(v) if landscape.sun(v)[4] else 0


def lake_part(v: View, out, above, x, y, gx):
    """The lake, up to the ground: one water, whatever the state's level is (that says where plants may stand)."""
    dy = np.maximum(y - landscape.WATER, 0)
    ink, streak = landscape.reflection(v, above, x, y, REFLECT)
    light = shine(v)
    sx, _sy, r, _moon, _up = landscape.sun(v)
    off = np.abs(x - sx + 2 * landscape.ripple(v, dy, y))
    wide = (r >> 1) + (dy >> 2)
    ends = np.clip(gx - y, 0, 1 << PATH_ENDS)
    many = (np.maximum(PATH_DASHES - PATH_FADES * dy, 0) * light * ends) >> (3 + PATH_ENDS)
    many = np.where(off * 2 < wide, many, many >> 1)
    clock = landscape.lake_clock(v, y)
    dash = landscape.hash3(v.land.seed, landscape.L_STREAK + 1, (((x + 3 * (y >> 1)) >> 2) << 9) + y + clock * 7) >> 24  # fmt: skip
    path = (off < wide) & ((y & 1) == 0) & (dash < many)
    ink = np.where(streak & ((light == 0) | (off >= wide + PATH_CLEAR)), I["WATER_STREAK"], ink)
    ink = np.where(path, I["WATER_GLINT"], ink)
    lake = y >= landscape.WATER
    out[lake] = ink[lake]


def turf_part(v: View, out, x, y, gx):
    """The ground's tufts, lit and dark; where it is dry it is the lit ones that are dry grass, near them in colour."""
    seed = v.land.seed
    across, down, lit, dark = v.world.turf
    land = y >= gx
    tx, ty = x % landscape.TEX_W, y % landscape.TEX_H
    tuft = landscape.noise(seed, landscape.L_CLUMP, tx * across + ty * down + landscape.OFF * 16, 5)
    moist = landscape.moisture(v)[np.minimum(x // 6, 79)]
    dry = landscape.noise(seed, landscape.L_DRY, tx * 16 + (ty >> 1) * 464 + landscape.OFF * 16, 5) > 150 + ((moist * 150) >> 8)  # fmt: skip
    deep = y > gx + 4
    ink = np.where(deep & (tuft < lit), np.where(dry, I["DRY"], I["GRASS_LIT"]), I["GRASS"])
    ink = np.where(deep & (tuft > dark), I["GRASS_DARK"], ink)
    ink = np.where(y < gx + 2, I["GRASS_LIT"], ink)
    out[land] = ink[land]


# ---- snow

WHITE = 4  # View.white from which the near grass is under it too
SNOWY = ONE // 2  # a plant's column white enough to whiten the plant


def snowy(v: View, c: int) -> bool:
    return int(v.columns[c, eco.SNOW]) > SNOWY


def patches(seed: int, x, y):
    """Value noise in 0..255 over the picture, a new value every 32 px by 16: soft patches, wider than deep."""
    i, j, f, g = x >> 5, y >> 4, x & 31, y & 15
    at = lambda a, b: landscape.hash3(seed, L_PATCH, (b << 8) + a) >> 24
    row = lambda b: at(i, b) + (((at(i + 1, b) - at(i, b)) * f) >> 5)
    a = row(j)
    return a + (((row(j + 1) - a) * g) >> 4)


SPECKS = 232  # of the grain's 256, over which deep snow has a shaded speck
DRIFT = 5  # columns either side of one whose snow is its own: a drift has no edge at a column's


def drift(v: View) -> np.ndarray:
    """Each column's snow, 0..256 in 16ths (so that a cell is drawn again seldom): the mean of those about it."""
    s = np.pad(v.columns[:, eco.SNOW] >> 16, DRIFT, mode="edge")
    n = 2 * DRIFT + 1
    return (np.convolve(s, np.ones(n, np.int64), "valid") // (n << 4)) << 4


def snow_part(v: View, out, x, y, gx):
    """Snow where it lies: by column, first in the hollows of the patches, then everywhere; shaded at its edges."""
    deep = drift(v)
    if not deep.any():
        return
    xc = np.maximum(x[0] - 3, 0)
    c0 = np.minimum(xc // 6, 79)
    c1 = np.minimum(c0 + 1, 79)
    here = deep[c0] + (((deep[c1] - deep[c0]) * (xc - 6 * c0) * 171) >> 10)
    grain = landscape.noise(v.land.seed, landscape.L_CLUMP, (x % landscape.TEX_W) * 16 + (y % landscape.TEX_H) * 208 + landscape.OFF * 16, 5)  # fmt: skip
    bare = ((patches(v.land.seed, x, y) * 7) >> 3) + (grain >> 4)
    reach = (here * 5) >> 2
    lies = (y >= gx) & (here > 0) & (bare < reach)
    edge = (bare >= reach - 8) | ((grain > SPECKS) & (y > gx + 3))
    out[lies] = np.where(edge, I["SNOW_DARK"], I["SNOW_LIT"])[lies]


def fall_part(v: View, out, x, y):
    """Rain; or, where it freezes, flakes."""
    if int(v.glob[2]) >= FROST:
        landscape.rain_part(v, out, x, y)
    elif v.rain > landscape.FALLS:
        wet, across, down = landscape.falling(v, x, y)
        i, j = (x % CW + 2 * across) % CW, (y % CH + down) % CH
        flake = ((i < 2) & (j < 2)) | ((i == 7) & (j == 10))
        out[wet & flake] = I["SNOW_LIT"]


# ---- what lives


def plants(v: View, out, lane: int):
    w, seed = v.world, v.land.seed
    sx = landscape.sun(v)[0]
    for c in range(garden.COLS):
        place = landscape.plant_place(v, c)
        if place is None or place[2] != lane or landscape.flight(v, c) < 256:
            continue
        x0, base, _ = place
        kind, growth, health, bloom = v.plant(c)
        g12 = max(0, growth) >> 12
        wilt = health < landscape.WILTS
        leaf, dark = (I["WILT"], I["WILT"]) if wilt else (I["LEAF"], I["LEAF_DARK"])
        if kind in (garden.GRASS, garden.FLOWER):
            a, b = max(0, x0 - 8), min(W, x0 + 9)
            o = out[:, a:b]
            y, x = np.mgrid[0:H, a:b].astype(np.int64)
            if kind == garden.GRASS:
                landscape.grass(o, x, y, x0, base, g12, leaf)
            else:
                petal = I["BLOOM_GOLD"] if bloom else I["BLOOM_RED"]
                blooms = growth > (ONE * 9) // 20 and not wilt
                landscape.flower(o, x, y, x0, base, g12, leaf, dark, petal if blooms else None)
            continue
        r = int(landscape.hash3(seed, L_PLACE, 64 + c) >> 24)
        shape = w.tree if kind == garden.TREE else w.shrub
        h = shape.least + ((g12 * shape.grows) >> 12)
        h -= (h * r) >> 10  # no two as high
        lit = I["SNOW_LIT"] if snowy(v, c) else leaf
        if kind == garden.TREE:
            second = lit if wilt or snowy(v, c) else I["LEAF_LIT"]
        else:
            second = I[w.berries] if growth > (ONE * 7) // 10 and not wilt else lit
        paint(out, shape, x0, base, h, (dark, lit, second, I[w.wood]), sx, seed + c, 1 if r & 1 else -1)  # fmt: skip


PUFF_INKS = ("GRASS_LIT", "GRASS_DARK", "WHITE")
SEED_INKS = ("WHITE", "TRUNK", "WHITE")


def sprites(v: View) -> list[tuple[landscape.Sprite, tuple[str, str, str]]]:
    """What moves in a frame, each with its inks, the last on top within its lane."""
    every = [*animals(v), *((s, SEED_INKS) for s in landscape.seeds(v, P["seed"]))]
    return [(s, i) for s, i in every if -32 < s.x0 < W][: landscape.SPRITES]


def animals(v: View):
    for k, a in enumerate(v.cast):
        if a.act == gait.GONE:
            continue
        px = a.px(v.phase)
        if a.act == gait.PUFF:
            # it goes up, hangs, and settles
            small = (a.count == gait.PUFFS and v.phase < 96) or a.count == 1
            yield (
                standing(v, "puff_small" if small else "puff_big", px, a.depth, 0, False),
                PUFF_INKS,
            )
            continue
        skin = v.world.skins[int(v.who[k])]
        if v.who[k] == eco.FLYER:
            yield from flyers(v, k, a, skin, px)
            continue
        f = gait.frame(k, a, skin, v.phase, v.t)
        yield standing(v, f.pose, px, a.depth, f.lift, a.left), skin.inks


def standing(v: View, pose: str, px: int, depth: int, lift: int, left: bool) -> landscape.Sprite:
    """An animal with its feet at px, `depth` in front of the ground line and lift px up."""
    rows = POSES[pose]
    base = int(landscape.ground_line(v, np.array([min(max(px, 0), W - 1)]))[0]) + depth
    lane = sum(depth >= d for d in landscape.LANES[1:])
    wide = len(rows[0])
    # turned round about its middle px
    x0 = px - (wide - 1 - wide // 2 if left else wide // 2)
    return landscape.Sprite(P[pose], lane, x0, base + 1 - len(rows) - lift, left)


def flyers(v: View, k: int, a: gait.Walker, skin: Skin, px: int):
    """A slot's few flyers, each on a beat of its own."""
    py = 40 + ((14 * int(landscape.sin256(((px + landscape.OFF) * 256) // 280))) >> 8)
    for j, (dx, dy) in enumerate(landscape.FLOCK):
        f = gait.wings(k + 3 * j, a, skin, v.phase)
        yield landscape.Sprite(P[f.pose], landscape.LANE_BIRDS, px - 7 + (-dx if a.left else dx), py + dy, a.left), skin.inks  # fmt: skip
