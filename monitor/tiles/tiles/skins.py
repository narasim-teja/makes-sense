"""The animals of the worlds (tiles.worlds) as pixels, and how each moves its legs.

A pose is rows of characters facing right: x the body, o its shade (eyes, legs, horns), w white, a dot see-through; two bits a
pixel, 32 at most a row. A gait is the poses of one stride, a new one every FRAME_PX px the animal has come: its phase is the
distance, so a foot on the ground stays where it stands while the body passes over it. The walkers' legs are made here from
where each foot is at each moment (_legs), the bodies drawn by hand.
"""

from dataclasses import dataclass

FRAME_PX = 2  # px of the way a frame of a gait lasts

DEER_HEAD = (
    "...............w...w..w..",
    "...............w.w.w..w..",
    "...............wwww.www..",
    ".................w.ww....",
    "..............xx.xxx.....",
    "...............xxxxxx....",
    ".................xxoxx...",
    ".................xxxxxxo.",
    "................xxxxxxx..",
    "................xxxxx....",
)
DEER_BODY = (
    "...............xxxxx.....",
    "..............xxxxxx.....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    "wxxxxxxxxxxxxxxxxxxx.....",
    "wxxxxxxxxxxxxxxxxxx......",
    ".xxxxxxxxxxxxxxxxxx......",
    ".xxxxxxxxxxxxxxxxx.......",
    ".xxxxwwwwwwwwxxxxx.......",
)
LYING = (
    "...............xxxxx.....",
    "..xxxxxxxxxx..xxxxxx.....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    "wxxxxxxxxxxxxxxxxxxxx....",
    "wxxxxxxxxxxxxxxxxxxxx....",
    ".xxxxxxxxxxxxxxxxxxxx....",
    "..oxxxxxwwwwwwxxxxoooo...",
    ".oooooo.......ooooooo....",
)
DEER_RUN = (
    "...............w..w...w..",
    "................ww.w.w...",
    "..................wwww...",
    "................xx.xxx...",
    ".................xxxxxx..",
    "...................xoxxo.",
    "w................xxxxxx..",
    "ww..............xxxxx....",
    ".xxxxxxxxxxxxxxxxxxxx....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    ".xxxxxxxxxxxxxxxxxx......",
    ".xxxxwwwwwwwwxxxxxx......",
)
ORYX_HEAD = (
    "............o..o.........",
    ".............o..o........",
    "..............o..o.......",
    "...............o..o......",
    "................o.oo.....",
    "................xxxx.....",
    ".................xooxx...",
    ".................xxxoww..",
    "................xxxxxww..",
    "................xxxx.....",
    "................xxxx.....",
)
ORYX_BODY = (
    "...............xxxxx.....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    "oxxxxxxxxxxxxxxxxxxx.....",
    "oxxxxxxxxxxxxxxxxxx......",
    "oxxxxxxxxxxxxxxxxxx......",
    "o.oooooooooooooooo.......",
    "o.xxwwwwwwwwwxxxxx.......",
)
ORYX_RUN = (
    "..........o..o...........",
    "...........oo.oo.........",
    ".............oo.oo.......",
    "...............oo.oo.....",
    ".................xxxxx...",
    "..................xooxx..",
    "oo...............xxxxoww.",
    "..o.............xxxxx....",
    "..xxxxxxxxxxxxxxxxxxx....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    ".xxxxxxxxxxxxxxxxxxx.....",
    ".xoooooooooooooooox......",
    ".xxxxwwwwwwwwxxxxxx......",
)
ORYX_LYING = (LYING[0], *LYING[1:6], "..ooooooooooooooxxoooo...", LYING[7])

FOX_HEAD = (
    "....................o..o..",
    "....................xo.xo.",
    "....................xxxxx.",
    "....................xxoxx.",
)
FOX_BODY = (
    ".xxx...............xxxxwwo",
    "xxxxxx..xxxxxxxxxxxxxwww..",
    "wxxxxxxxxxxxxxxxxxxxxw....",
    "wwxxxxxxxxxxxxxxxxxxxw....",
    ".wwxx..xxxxxxxxxxxxxw.....",
    "........xxxxwwwwxxxx......",
)
FOX_CURLED = (
    "..............o..o....",
    "..............xo.xo...",
    "....xxxxxxx...xxxxx...",
    "..xxxxxxxxxxxxxxoxx...",
    ".xxxxxxxxxxxxxxxxxwwo.",
    ".xxxxxxxxxxxxxxxwww...",
    "xxxxxxxxxxxxxxxxx.....",
    "xxxoooooooxxxxxwww....",
    ".xxxxxxxxxxxxxwwww....",
)
FOX_POUNCE = (
    "...................o..o..",
    "...................xo.xo.",
    "..................xxxoxx.",
    "................xxxxxxwwo",
    "..............xxxxxxxww..",
    "............xxxxxxxxxw...",
    "..........xxxxxxxxxx.oo..",
    "........xxxxxxxxxxxoo.oo.",
    ".xxx...xxxxxxxxxxx..oo...",
    "xxxxxxxxxxxxxwww.....o...",
    "wwxxxx.xxxxww............",
    ".www....xxoo.............",
    "........oo.oo............",
    ".........oo.oo...........",
)

SEED = (
    "....x.x.x....",
    "..x..xxx..x..",
    ".x.x.xxx.x.x.",
    "..xxxxxxxxx..",
    "x..xxxxxxx..x",
    ".xxx.xxx.xxx.",
    "...x..x..x...",
    "......x......",
    "......x......",
    "......o......",
    "......oo.....",
)

PUFF_SMALL = (
    "..........x..........",
    "...x.....xxx....x....",
    "....xx..xxxxx..xx....",
    "...xxxxxxxxxxxxxxx...",
    "..xxxxxxwxxxxxxxxxx..",
    ".xxoxxxxxxxxxwxxxoxx.",
    "xxxxxoxxxxxxxxxoxxxxx",
    ".xoxxxxooxxoxxxxxxox.",
)
PUFF_BIG = (
    "..........xx......x.......",
    "...x.....xxxx....xx...x...",
    "...xx...xxwxxx..xxxx.xx...",
    "....xxxxxxxxxxxxxxxxxxx...",
    "..xxxxxxxxxxxxxxxxxxxxxx..",
    ".xxxxwxxxxxxxxxxxwxxxxxxx.",
    ".xxxxxxxxxxxxxxxxxxxxxxx..",
    "xxxxxxxxxxxwxxxxxxxxxxxxx.",
    "xxxoxxxxxxxxxxxxxxxxxoxxxx",
    "xxxxxxxoxxxxxxxxxxoxxxxxxx",
    ".xxxxoxxxxxxoxxxxxxxxxoxx.",
    ".xoxxxxxoxxxxxxoxxoxxxxo..",
    "..oxxoo.oxxoo..oxxooxoo...",
)

HARE = (  # a hop: crouched, pushing off, stretched, gathered, reaching down, landed
    (
        "...........oo.....",
        "..........oxx.....",
        "....xxxx..xxxx....",
        "..xxxxxxxxxxxoxx..",
        ".xxxxxxxxxxxxxxx..",
        "wxxxxxxxxxxxxx....",
        "wwxxxxxxxxxxxx....",
        ".xxxxxooxxxoxx....",
        "..ooooo....oo.....",
    ),
    (
        "............oo....",
        "...........oxx....",
        "...........xxxx...",
        ".....xxxxxxxxoxx..",
        "...xxxxxxxxxxxxx..",
        ".wxxxxxxxxxxxx....",
        ".wwxxxxxxxxxxx....",
        "..xxxxxx..oxxo....",
        "..xxx.......oo....",
        "..ooo.............",
    ),
    (
        "...........oo.....",
        "..........oxxx....",
        "...xxxxx..xxxxx...",
        ".xxxxxxxxxxxxoxx..",
        "wxxxxxxxxxxxxxxx..",
        "wwxxxxxxxxxxxx....",
        ".xxxxxxxxxxoxxxx..",
        "xxx..........xxoo.",
        "oo................",
    ),
    (
        "..........oo......",
        ".........oxxx.....",
        "....xxxxxxxxxx....",
        "..xxxxxxxxxxxoxx..",
        ".wxxxxxxxxxxxxxx..",
        ".wwxxxxxxxxxxx....",
        "..xxxxxxxxxoxx....",
        "...xxxxoo..xxoo...",
        "....ooo...........",
    ),
    (
        "..........oo......",
        "..........xxo.....",
        "....xxxx..xxxx....",
        "..xxxxxxxxxxxoxx..",
        ".wxxxxxxxxxxxxxx..",
        ".wwxxxxxxxxxxx....",
        "..xxxxxxxxxxxxx...",
        "...xxxxoo...oxxo..",
        "....ooo.......oo..",
    ),
    (
        "..........oo......",
        "..........oxx.....",
        "....xxxxx.xxxx....",
        "..xxxxxxxxxxxoxx..",
        ".wxxxxxxxxxxxxxx..",
        ".wwxxxxxxxxxxx....",
        "..xxxxxxxxxxxx....",
        "...xxxxxoo..xxx...",
        ".....oooo...oxx...",
        ".............oo...",
    ),
)
HARE_SITS = (
    "..........ox.xx...",
    "..........ox.xx...",
    "..........oxxxx...",
    "...........xxxx...",
    "....xxxx..xxxoxx..",
    "..xxxxxxxxxxxxxx..",
    ".xxxxxxxxxxxxxx...",
    "wxxxxxxxxxxxxx....",
    "wwxxxxoxxxxxx.....",
    ".xxxxxoxxxoxx.....",
    "..oooooo...oo.....",
)
HARE_NIBBLES = (
    "...........oo.....",
    "..........oxx.....",
    "....xxxx..xxx.....",
    "..xxxxxxxxxxxx....",
    ".xxxxxxxxxxxxxx...",
    "wxxxxxxxxxxxxoxx..",
    "wwxxxxoxxxxxxxxx..",
    ".xxxxxoxxxoxxxx...",
    "..oooooo...oo.....",
)
HARE_CHEWS = (
    "..................",
    "..........ooo.....",
    "....xxxx..xxxx....",
    "..xxxxxxxxxxxx....",
    ".xxxxxxxxxxxxxx...",
    "wxxxxxxxxxxxxxxx..",
    "wwxxxxoxxxxxxoxx..",
    ".xxxxxoxxxoxxxxx..",
    "..oooooo...ooxx...",
)
HARE_LOAF = (
    "...........oo.....",
    ".....xxxx.oxxxx...",
    "...xxxxxxxxxxoxx..",
    "..xxxxxxxxxxxxxxx.",
    ".wxxxxxxxxxxxxxx..",
    ".wwxxxxxxxxxxxx...",
    "..ooxxxxoooxxoo...",
)
CRAB_BODY = (  # claws up, claws out
    (
        ".xx...........xx.",
        "xx.x..o...o..x.xx",
        "xxx...x...x...xxx",
        ".xx.xxxxxxxxx.xx.",
        "..xxxxxxxxxxxxx..",
        "...xwxxxxxxxwx...",
        "...xxxxxxxxxxx...",
        "....ooooooooo....",
    ),
    (
        ".................",
        ".xx...o...o...xx.",
        "xx.x..x...x..x.xx",
        "xxxxxxxxxxxxxxxxx",
        "..xxxxxxxxxxxxx..",
        "...xwxxxxxxxwx...",
        "...xxxxxxxxxxx...",
        "....ooooooooo....",
    ),
)
CRAB_TUCKED = (
    "......o...o......",
    "....xxxxxxxxx....",
    "..xxxxxxxxxxxxx..",
    ".xxxwxxxxxxxwxxx.",
    ".xxoxxxxxxxxxoxx.",
    "..xx.ooooooo.xx..",
)
SEAL_BODY = (  # chest up, the back humped, half way
    (
        "....................xxxx..",
        "...................xxxoxx.",
        "...................xxxxxxo",
        "..................xxxxxx..",
        "..............xxxxxxxxx...",
        ".......xxxxxxxxxxxxxxxx...",
        "xx..xxxxxxxxxxxxxxxxxx....",
        ".xxxxxxxxxwwwwwwwwxxx.....",
        "xx..xxxwwwwwwwwwxxxx......",
    ),
    (
        "..........................",
        "....................xxxx..",
        "..........xxxxx....xxxoxx.",
        "........xxxxxxxxx.xxxxxxxo",
        "......xxxxxxxxxxxxxxxxxx..",
        "..xx.xxxxxxxxxxxxxxxxxx...",
        "...xxxxxxxwwwwxxxxxxxx....",
        "..xxxxxxwwwwwwwxxxxxx.....",
        ".xx..xxxwwwwwwwxxxxx......",
    ),
    (
        "..........................",
        "..........................",
        "....................xxxx..",
        "........xxxxx......xxxoxx.",
        ".....xxxxxxxxxxxx.xxxxxxxo",
        "xx.xxxxxxxxxxxxxxxxxxxxx..",
        ".xxxxxxxxxxwwwwwxxxxxxx...",
        "xx.xxxxxwwwwwwwwwxxxxx....",
        "x....xxxwwwwwwwwxxxxx.....",
    ),
)
SEAL_FLAT = (
    ".......xxxxxxxxx..........",
    "x..xxxxxxxxxxxxxxxx.xxxx..",
    "xxxxxxxxxxxxxxxxxxxxxxoxx.",
    ".xxxxxwwwwwwwwwxxxxxxxxxo.",
    "xx.ooooooooooooooooxxoo...",
)
WINGS_UP = (
    "..x.........x..",
    "..xx.......xx..",
    "...xxx...xxx...",
    "....xxxxxxx....",
    "......xxx......",
    ".......x.......",
)
WINGS_DOWN = (
    "...............",
    "......xxx......",
    "....xxxxxxx....",
    "..xxxx...xxxx..",
    ".xx.........xx.",
    ".x...........x.",
)
WINGS = (  # up, level, down, level again: a beat
    WINGS_UP,
    ("...............", "...............", "xxxxx.xxx.xxxxx", "...xxxxxxxxx...", ".......x......."),
    WINGS_DOWN,
)  # fmt: skip
GULL_WINGS = (
    (
        "oo.............oo",
        ".wxx.........xxw.",
        "..wxxx.....xxxw..",
        "....wxxx.xxxw....",
        "......wwwww......",
        ".......www.......",
    ),
    (
        ".................",
        ".................",
        "ooxxxx.....xxxxoo",
        "..wwwxxxwxxxwww..",
        "......wwwww......",
        ".......www.......",
    ),
    (
        ".................",
        ".......www.......",
        "....xxxwwwxxx....",
        "..xxxw.www.wxxx..",
        ".xxw.........wxx.",
        "oo.............oo",
    ),
)

# ---- the walkers: legs for each moment of a stride of 6 frames


@dataclass(frozen=True)
class Frame:
    """A moment of a gait: its pose, how far off the ground, and the column of each foot that stands (foot, column)."""

    pose: str
    lift: int = 0
    stands: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Leg:
    """Where a leg joins the body (column), which way its joint bends, whether it is the far one, and by how many frames its
    stride is behind."""

    hip: int
    bends: int
    far: bool
    walk: int
    run: int


# A foot over a stride: (px before the hip, px up), a frame each. On the ground it goes back FRAME_PX a frame: it stands still
# while the body moves on.
STEP = ((3, 0), (1, 0), (-1, 0), (-3, 0), (-2, 2), (2, 2))
BOUND = ((1, 0), (-1, 0), (-5, 1), (-4, 3), (1, 3), (4, 2))
PAD = 2  # columns added on both sides of a body, for the legs to reach into


def _line(grid, a, b, ink):
    (x0, y0), (x1, y1) = a, b
    n = max(abs(x1 - x0), abs(y1 - y0), 1)
    for i in range(n + 1):
        x, y = (2 * x0 * n + 2 * (x1 - x0) * i + n) // (2 * n), (2 * y0 * n + 2 * (y1 - y0) * i + n) // (2 * n)  # fmt: skip
        if 0 <= y < len(grid) and 0 <= x < len(grid[0]):
            grid[y][x] = ink


def _legs(width: int, rows: int, legs, feet):
    """The rows under a body: each leg from its hip by its joint to its foot, the far ones first and in shade."""
    grid = [["."] * width for _ in range(rows + 1)]  # the first row lies on the body's last
    for leg, (dx, up) in sorted(zip(legs, feet, strict=True), key=lambda z: not z[0].far):
        hip, foot = leg.hip + PAD, (leg.hip + PAD + dx, rows - up)
        joint = (hip + (dx + (dx > 0)) // 2 + leg.bends, (rows - up + 1) // 2)
        if not leg.far:
            _line(grid, (hip + 1, 0), (joint[0] + 1, joint[1] - 1), "x")
        _line(grid, (hip, 0), joint, "o" if leg.far else "x")
        _line(grid, joint, foot, "o")
        if up == 0 and foot[0] + 1 < width:
            grid[rows][foot[0] + 1] = "o"
    return tuple("".join(r) for r in grid[1:])


def _pad(rows):
    return tuple("." * PAD + r + "." * PAD for r in rows)


def _gait(name, bodies, lifts, legs, rows, path, behind):
    """A stride's frames, and the poses they show: body f over the legs at that moment."""
    poses, frames = {}, []
    for f in range(len(path)):
        at = [(f - behind(leg)) % len(path) for leg in legs]
        body = _pad(bodies[f % len(bodies)])
        poses[f"{name}{f}"] = body + _legs(len(body[0]), rows, legs, [path[i] for i in at])
        stands = tuple(
            (k, leg.hip + PAD + path[i][0]) for k, (leg, i) in enumerate(zip(legs, at, strict=True)) if path[i][1] == 0
        )  # fmt: skip
        frames.append(Frame(f"{name}{f}", lifts[f % len(lifts)], stands))
    return poses, tuple(frames)


def _walker(name, stand, run, legs, rows):
    """Its walk, its run, and how it stands."""
    walks, walk = _gait(f"{name}_walk", (stand,), (0,), legs, rows, STEP, lambda leg: leg.walk)
    runs, runs_on = _gait(f"{name}_run", (run,), (2, 0, 0, 2, 0, 0), legs, rows, BOUND, lambda leg: leg.run)  # fmt: skip
    square = [(-1 if leg.far == (leg.bends < 0) else 1, 0) for leg in legs]
    body = _pad(stand)
    stood = {f"{name}_stand": body + _legs(len(body[0]), rows, legs, square)}
    return {**walks, **runs, **stood}, walk, runs_on


# hind and fore, near and far: a walk is a hind foot, the fore one of its side, then the other side; a run is a bound, both
# hind feet, then both fore ones a little apart, with a flight after each pair
_HOOFED = (Leg(3, -1, False, 0, 1), Leg(5, -1, True, 3, 1), Leg(14, 0, False, 1, 4), Leg(16, 0, True, 4, 4))  # fmt: skip
_PAWED = (Leg(9, -1, False, 0, 1), Leg(11, -1, True, 3, 1), Leg(17, 0, False, 1, 4), Leg(19, 0, True, 4, 4))  # fmt: skip
# the px of a stride at which a walk may become a run, and a run a walk: a foot that stands before and after stands still
TO_RUN, TO_WALK = (4, 5, 6), (2, 3, 4)

FOX_LOW = (  # stalking: the head no higher than the back
    "..........................",
    "....................o..o..",
    ".........xxxxx......xoxxo.",
    "......xxxxxxxxxxxxxxxxxoxx",
    "...xxxxxxxxxxxxxxxxxxxxwwo",
    "xxxxxxxxxxxxxxxxxxxxxxww..",
    "wwxx....xxxxwwwwxxxxx.....",
)
FOX_FAST = (
    ".....................o..o.",
    ".....................xoxx.",
    "xxxx.................xxoxx",
    "wxxxxxx..xxxxxxxxxxxxxxwwo",
    ".wwxxxxxxxxxxxxxxxxxxxww..",
    "....xxxxxxxxxxxxxxxxxxw...",
    "........xxxxwwwwxxxxxx....",
)
DEER_DOWN = (  # neck and head to the grass, from the shoulder
    "xxx......",
    "xxxx.....",
    ".xxxx....",
    "..xxxx...",
    "...xxx..w",
    "...xxxxw.",
    "...xxxxww",
    "....xoxx.",
    "....xxxx.",
    ".....xxx.",
    ".....xxo.",
)
ORYX_DOWN = (
    "xxx......",
    "xxxx.....",
    ".xxxx....",
    "..xxxx...",
    "...xxx.oo",
    "...xxxo.o",
    "...xxxoo.",
    "....xoxx.",
    "....xoxw.",
    ".....xww.",
    ".....wwo.",
)


def _over(rows, piece, x, y):
    """A piece laid over a pose."""
    grid = [list(r) for r in rows]
    for j, row in enumerate(piece):
        for i, ch in enumerate(row):
            if ch != "." and y + j < len(grid):
                grid[y + j][x + i] = ch
    return tuple("".join(r) for r in grid)


def _grazes(name, stood, head, down):
    """Head down in the grass, and a px lower as it chews."""
    trunk = stood[head + 2 :]  # under the head and the neck
    return {f"{name}_eat{k}": _over(trunk, down, 16 + PAD, k) for k in (0, 1)}


_deer, DEER_WALK, DEER_BOUND = _walker("deer", DEER_HEAD + DEER_BODY, DEER_RUN, _HOOFED, 7)
_oryx, ORYX_WALK, ORYX_BOUND = _walker("oryx", ORYX_HEAD + ORYX_BODY, ORYX_RUN, _HOOFED, 7)
_fox, FOX_WALK, FOX_BOUND = _walker("fox", FOX_HEAD + FOX_BODY, FOX_FAST, _PAWED, 4)
_low, FOX_STALK, _ = _walker("foxlow", FOX_LOW, FOX_FAST, _PAWED, 3)
_low = {n: p for n, p in _low.items() if "run" not in n}

_HOP_LIFT, _LEAP_LIFT = (0, 0, 2, 3, 1, 0), (0, 0, 3, 5, 2, 0)
_HOP_STANDS = (((0, 5), (1, 11)), ((0, 3),), (), (), (), ((1, 13),))
HARE_HOP, HARE_LEAP = (
    tuple(Frame(f"hare_hop{f}", up[f], _HOP_STANDS[f]) for f in range(6))
    for up in (_HOP_LIFT, _LEAP_LIFT)
)

# a crab's legs go in two sets, one standing while the other steps; a seal hauls itself over a flipper that stands
_CRAB_LEGS = tuple(Leg(h, b, False, w, w) for h, b, w in ((4, -1, 0), (6, -1, 2), (10, 1, 0), (12, 1, 2)))  # fmt: skip
_SCUTTLE = ((1, 0), (-1, 0), (-1, 1), (1, 1))
_crab, CRAB_SCUTTLE = _gait(
    "crab_walk", (CRAB_BODY[0], CRAB_BODY[1]), (0,), _CRAB_LEGS, 3, _SCUTTLE, lambda leg: leg.walk
)
_FLIPPER = (Leg(18, 0, False, 0, 0),)
_HAUL = ((3, 0), (1, 0), (-1, 0), (1, 1))
_seal, SEAL_HAUL = _gait(
    "seal_haul", (SEAL_BODY[2], SEAL_BODY[1], SEAL_BODY[2], SEAL_BODY[0]), (0,), _FLIPPER, 2, _HAUL, lambda leg: leg.walk
)  # fmt: skip


def _beat(name):
    return tuple(Frame(f"{name}{k}") for k in (0, 1, 2, 1))


def _padded(rows, width):
    left = (width - len(rows[0])) // 2
    return tuple(("." * left + r).ljust(width, ".") for r in rows)


POSES = {
    **{f"hare_hop{f}": p for f, p in enumerate(HARE)},
    "hare_sit": HARE_SITS, "hare_eat0": HARE_NIBBLES, "hare_eat1": HARE_CHEWS, "hare_loaf": HARE_LOAF,
    **_deer, **_grazes("deer", _deer["deer_stand"], len(DEER_HEAD), DEER_DOWN), "deer_lie": _pad(DEER_HEAD + LYING),
    **_oryx, **_grazes("oryx", _oryx["oryx_stand"], len(ORYX_HEAD), ORYX_DOWN), "oryx_lie": _pad(ORYX_HEAD + ORYX_LYING),
    **_fox, **_low, "fox_curled": _padded(FOX_CURLED, 30), "fox_pounce": _padded(FOX_POUNCE, 30),
    **_crab, "crab_snips": _pad(CRAB_BODY[1]) + _crab["crab_walk0"][len(CRAB_BODY[0]) :],
    "crab_tucked": _padded(CRAB_TUCKED, 21),
    **_seal, "seal_flat": _pad(SEAL_FLAT),
    **{f"wings{k}": p for k, p in enumerate(WINGS)}, **{f"gull{k}": p for k, p in enumerate(GULL_WINGS)},
    "seed": SEED, "puff_small": PUFF_SMALL, "puff_big": PUFF_BIG,
}  # fmt: skip


@dataclass(frozen=True)
class Skin:
    """What a species looks like, and how it goes about: its poses standing, eating (two), lying and stalking, its gaits, its
    leap; the px between the places it may stop at (whole strides of a hopper), how far its state may be ahead before it sets
    off, and its pace then (px a step of the world); its inks for x, o and w."""

    stands: str
    eats: tuple[str, str]
    lies: str
    crouches: str
    walk: tuple[Frame, ...]
    run: tuple[Frame, ...]
    stalk: tuple[Frame, ...]
    leap: str
    stops: int
    lag: int
    pace: int
    inks: tuple[str, str, str]


_SMALL, _LARGE = ("FUR", "FUR_DARK", "WHITE"), ("BIG", "BIG_DARK", "WHITE")
HARE_SKIN = Skin("hare_sit", ("hare_eat0", "hare_eat1"), "hare_loaf", "hare_eat0", HARE_HOP, HARE_LEAP, HARE_HOP, "hare_hop2",
                 12, 12, 6, _SMALL)  # fmt: skip
DEER_SKIN = Skin("deer_stand", ("deer_eat0", "deer_eat1"), "deer_lie", "deer_stand", DEER_WALK, DEER_BOUND, DEER_WALK,
                 "deer_run2", 6, 9, 3, _LARGE)  # fmt: skip
ORYX_SKIN = Skin("oryx_stand", ("oryx_eat0", "oryx_eat1"), "oryx_lie", "oryx_stand", ORYX_WALK, ORYX_BOUND, ORYX_WALK,
                 "oryx_run2", 6, 9, 3, _LARGE)  # fmt: skip
FOX_SKIN = Skin("fox_stand", ("fox_stand", "fox_stand"), "fox_curled", "foxlow_stand", FOX_WALK, FOX_BOUND, FOX_STALK,
                "fox_pounce", 6, 9, 3, ("HUNTER", "HUNTER_DARK", "WHITE"))  # fmt: skip
CRAB_SKIN = Skin("crab_walk0", ("crab_walk0", "crab_snips"), "crab_tucked", "crab_tucked", CRAB_SCUTTLE, CRAB_SCUTTLE,
                 CRAB_SCUTTLE, "crab_walk0", 8, 8, 2, _SMALL)  # fmt: skip
SEAL_SKIN = Skin("seal_haul3", ("seal_flat", "seal_flat"), "seal_flat", "seal_flat", SEAL_HAUL, SEAL_HAUL, SEAL_HAUL,
                 "seal_haul1", 8, 8, 2, _LARGE)  # fmt: skip
BIRD_SKIN, GULL_SKIN = (
    Skin(f"{n}1", (f"{n}1", f"{n}1"), f"{n}1", f"{n}1", _beat(n), _beat(n), _beat(n), f"{n}1", 1, 0, 0, inks)
    for n, inks in (("wings", ("BIRD", "BIRD", "BIRD")), ("gull", ("BIRD", "BIG_DARK", "BIRD")))
)  # fmt: skip
