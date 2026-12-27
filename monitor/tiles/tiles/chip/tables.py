"""The four worlds as chip.h carries them for worlds.c, worlds_back.c, worlds_front.c and gait.c: tiles.worlds' and tiles.gait's
constants and tiles.atlas' rows (the C follows those modules bit for bit; tests/test_chip_worlds.py holds them equal). A world is
data here as it is there: a row of numbers (art()), its colours, its palette groups.

Everything in flash is 32-bit words, because a chip may have no data cache: on the HP M27f a word from flash takes ~166 cycles and
a byte or a half ~426 (measured). What a pixel or a cell needs is copied to RAM when a world begins (AREAS, and the row's first
WORLD_HOT numbers)."""

from functools import cache

import numpy as np

from .. import atlas, canvas, gait, garden, landscape, light, live, palette, skins, worlds
from .. import ecosystem as eco

NAMES = tuple(eco.BIOMES)  # a world's place here is its biome's in the blob (tiles.chip.blob)
WORLDS = tuple(atlas.WORLDS[n] for n in NAMES)
SKINS = tuple(dict.fromkeys(s for w in WORLDS for s in w.skins))
STRIDE = max(len(f) for s in SKINS for f in (s.walk, s.run, s.stalk))
SKIN_BYTES = 16  # of a skin before its gaits' frames

# The most numbers of a world's row the C keeps in RAM (tiles.chip.plan has their place; layout() refuses more).
ROW_ROOM = 336

# The picture's RAM beside the program's statics (tiles.chip.plan puts it past the last byte the model's step writes): by art px
# across, by px of the texture tile, by column, by cell.
AREAS = (
    ("ground_px", landscape.W),
    ("crest", landscape.W),
    ("hazed", landscape.W),
    ("turf", landscape.TEX_W * landscape.TEX_H),
    ("grain", landscape.TEX_W * landscape.TEX_H),
    ("sine", 2 * 65),
    ("plants", 6 * garden.COLS),
    ("pick", canvas.CELLS),
    ("colours", 3 * worlds.NINKS),  # every ink's in the frame
    ("made", live.LIVE * canvas.PER),  # tiles.live's groups' inks
)


# ---------------------------------------------------------------- a world's row of numbers

PART = 11  # numbers a part: its kind, then what the kind has
KINDS = {worlds.Cone: 0, worlds.Stem: 1, worlds.Frond: 2, worlds.Blob: 3}
# numbers a shape: its first part, how many, least, grows, its reach either way, up and down (256ths of its height)


def _part(p) -> list[int]:
    if isinstance(p, worlds.Stem):
        own = [p.x, p.y0, p.y1, p.w, p.lean, p.bow, p.taper, p.body, p.lit, int(p.ribbed)]
    elif isinstance(p, worlds.Frond):
        own = [p.x, p.y, p.reach, p.rise, p.drop, p.w, p.taper, p.body, p.lit, int(p.combed)]
    elif isinstance(p, worlds.Blob):
        own = [p.x, p.y, p.rx, p.ry, p.specks]
    else:
        own = []
    return [KINDS[type(p)], *own] + [0] * (PART - 1 - len(own))


def _box(p) -> tuple[int, int, int]:
    """How far a part reaches from where its plant stands, in 256ths of the plant's height: to either side, up, down."""
    k = np.arange(257)
    if isinstance(p, worlds.Cone):
        return 56, 256, 15
    if isinstance(p, worlds.Blob):
        return abs(p.x) + p.rx, p.y + p.ry, 0  # it is cut at the ground
    if isinstance(p, worlds.Stem):
        k = k[(k >= p.y0) & (k <= p.y1)]
        x = p.x + (p.lean * k) / 256 + (p.bow * k * k) / 65536
        return int(np.abs(x).max()) + p.w + 1, p.y1, max(0, -p.y0)
    y = p.y + (p.rise * k) / 256 - (p.drop * k * k) / 65536
    return (
        max(abs(p.x), abs(p.x + p.reach)) + 1,
        int(y.max()) + p.w + 1,
        max(1, p.w + 1 - int(np.floor(y.min()))),
    )


def _shapes(w: worlds.World) -> list[worlds.Shape]:
    return list(dict.fromkeys((w.tree, w.shrub, *(s for s, *_ in w.frame))))


def _shape(w: worlds.World, s: worlds.Shape) -> list[int]:
    all_of = _shapes(w)
    first = sum(len(o.parts) for o in all_of[: all_of.index(s)])
    boxes = np.array([_box(p) for p in s.parts]).max(0).tolist()
    return [first, len(s.parts), s.least, s.grows, *boxes]


def _swells(those) -> list[list[int]]:
    return [[s.layer, s.foot, s.high, s.p, worlds.I[s.ink]] for s in those]


def _ink(name: str | None) -> int:
    return -1 if name is None else worlds.I[name]


def _rows(w: worlds.World) -> list[tuple[str, list]]:
    """Every number of a world's row, by name: a list of numbers, or of equal lists. Down to COLD the C keeps them in RAM."""
    f = w.far
    return [
        ("SHORE", [w.shore]),
        ("CLEAR", [w.clear]),
        ("BLADES", [worlds.I[n] for n in w.blades]),
        ("WOOD", [worlds.I[w.wood]]),
        ("BERRIES", [worlds.I[w.berries]]),
        ("SHEAR", [f.shear]),
        ("WANDER", [f.wander]),
        ("CAP", list(f.cap)),
        ("SNOWED", list(w.snowed)),
        ("HAZE", list(f.haze)),
        ("SKINS", [SKINS.index(s) for s in w.skins]),
        ("TREE", _shape(w, w.tree)),
        ("SHRUB", _shape(w, w.shrub)),
        ("FRAME", [[*_shape(w, s), x, base, h] for s, x, base, h in w.frame]),
        ("MARKS", [[m.layer, m.slope, m.depth, m.row, m.p, m.over, _ink(m.lit), _ink(m.dark), m.fade] for m in f.marks]),
        ("BEHIND", _swells(w.behind)),
        ("BEFORE", _swells(w.before)),
        ("FORESTS", [[layer, *trees, end, worlds.I[ink]] for layer, trees, end, ink in w.forests]),
        ("AURORA", [[*a[:4], worlds.I[a[4]]] for a in w.aurora]),
        ("PARTS", [_part(p) for s in _shapes(w) for p in s.parts]),
        ("FALL", [list(p) for p in f.fall]),
        ("FOOT", [f.foot]),
        ("ROUGH", list(f.rough)),
        ("COLD", [0]),  # its place alone says where the rest begin
        ("PEAKS", [list(p) for p in w.peaks]),
        ("TURN", [f.turn]),
        ("TURF", list(w.turf)),
    ]  # fmt: skip


@cache
def layout() -> tuple[dict[str, int], dict[str, tuple[int, int]], int]:
    """Where each name's numbers begin in every world's row; for a list of lists the most any world has and how long each is
    (its count is the number before its first); a row's length."""
    rows = [_rows(w) for w in WORLDS]
    at, lists, n = {}, {}, 0
    for k, (name, values) in enumerate(rows[0]):
        each = [r[k][1] for r in rows]
        if all(v and not isinstance(v[0], list) for v in each):
            assert len({len(v) for v in each}) == 1, name
            at[name], n = n, n + len(values)
            continue
        size = max(len(v[0]) if v else 0 for v in each)
        lists[name] = (max(map(len, each)), size)
        at[name], n = n + 1, n + 1 + lists[name][0] * size
    assert at["COLD"] <= ROW_ROOM, "the worlds' rows have outgrown their RAM"
    return at, lists, n + n % 2


def art(w: worlds.World) -> np.ndarray:
    at, lists, n = layout()
    out = np.zeros(n, np.int64)
    for name, values in _rows(w):
        if name in lists:
            out[at[name] - 1] = len(values)
        flat = np.array(values, np.int64).reshape(-1)
        out[at[name] : at[name] + len(flat)] = flat
    assert np.abs(out).max() < 2**15
    return out


# ---------------------------------------------------------------- words

COST_WORDS = (worlds.NINKS + 1) // 2  # a group's costs, two inks a word
NEAR_WORDS = -(-worlds.NINKS // 16)  # a group's values, sixteen inks a word


def _halves(values) -> np.ndarray:
    a = np.asarray(values, np.int64).reshape(-1) & 0xFFFF
    a = np.concatenate([a, np.zeros(len(a) % 2, np.int64)])
    return a[::2] | a[1::2] << 16


def _bytes(values) -> np.ndarray:
    a = np.asarray(values, np.int64).reshape(-1)
    assert 0 <= a.min() and a.max() < 256
    a = np.concatenate([a, np.zeros(-len(a) % 4, np.int64)]).reshape(-1, 4)
    return a[:, 0] | a[:, 1] << 8 | a[:, 2] << 16 | a[:, 3] << 24


def _colours(w: worlds.World) -> np.ndarray:
    """An ink's four colours (tiles.worlds.World.colour) with its kind over each."""
    c = w.colour
    return c[..., 0] | c[..., 1] << 8 | c[..., 2] << 16 | worlds.KIND[:, None] << 24


def _tint() -> np.ndarray:
    t = worlds.TINT
    three = lambda a: a[..., 0] | a[..., 1] << 10 | a[..., 2] << 20
    return np.stack([three(t[..., :3]), three(t[..., 3:])], -1)


def _groups(g: canvas.Groups) -> dict[str, np.ndarray]:
    near = g.near.reshape(live.FIXED, -1)
    near = np.pad(near, ((0, 0), (0, 16 * NEAR_WORDS - near.shape[1])))
    near = (near.reshape(live.FIXED, NEAR_WORDS, 16) << 2 * np.arange(16)).sum(-1)
    cost = np.pad(g.cost, ((0, 0), (0, 2 * COST_WORDS - g.cost.shape[1])))
    dist = np.pad(g.dist, ((0, 0), (0, 2 * COST_WORDS - g.dist.shape[1])))
    near_masks = [sum(1 << j for j in np.flatnonzero(row <= g.akin).tolist()) for row in g.dist]
    masks = [sum(1 << k for k in those) for those in g.candidates]
    return {
        "inks": _bytes(g.inks),
        "near": near,
        "cost": _halves(cost),
        "dist": _halves(dist),
        "akin": np.array([[m & 0xFFFFFFFF, m >> 32] for m in near_masks]),
        "candidates": np.array([[m & 0xFFFFFFFF, m >> 32] for m in masks]),
    }


def _own() -> np.ndarray:
    """An ink's weight where a cell may have four of its own, and over it how much more often than elsewhere it is counted."""
    own, weight = palette.own_weight(), palette.ink_weight()
    assert not (own % weight).any() and own.max() * landscape.CH * landscape.CW < 2**16
    return own | (own // weight - 1) << 16


def pose_words(rows) -> list[int]:
    """Its rows from the top, each in words of sixteen px, two bits a px: 0 see-through, 1 x, 2 o, 3 w."""
    bits = lambda part: sum(".xow".index(ch) << 2 * i for i, ch in enumerate(part))
    return [bits(r[i : i + 16]) for r in rows for i in range(0, len(r), 16)]


def _pose(k: int) -> int:
    """Where pose k's words begin, how many rows it has, how wide it is."""
    first = sum(len(pose_words(p)) for p in worlds.POSE_ROWS[:k])
    rows = worlds.POSE_ROWS[k]
    assert first < 2**12 and len(rows) < 32 and len(rows[0]) <= 32
    return first | len(rows) << 12 | len(rows[0]) << 17


def _skin(s: skins.Skin) -> np.ndarray:
    p = worlds.P
    gaits = (s.walk, s.run, s.stalk)
    head = [
        p[s.stands],
        p[s.eats[0]],
        p[s.eats[1]],
        p[s.lies],
        p[s.crouches],
        p[s.leap],
        s.stops,
        s.lag,
        s.pace,
    ]
    head += [len(g) for g in gaits]
    head += [0] * (SKIN_BYTES - len(head))
    frames = [[p[f.pose], f.lift] for g in gaits for f in (*g, *g[:1] * (STRIDE - len(g)))]
    return _bytes(head + np.array(frames).reshape(-1).tolist())  # fmt: skip


SKIN_FIELDS = (
    "STANDS",
    "EATS",
    "EATS1",
    "LIES",
    "CROUCHES",
    "LEAP",
    "STOPS",
    "LAG",
    "PACE",
    "FRAMES",
)


def _triples() -> list[int]:
    """A sprite's inks for x, o and w: each skin's, then a puff's, then a seed's."""
    those = [*(s.inks for s in SKINS), worlds.PUFF_INKS, worlds.SEED_INKS]
    return [sum(worlds.I[n] << 8 * k for k, n in enumerate(t)) for t in those]


def _sine() -> np.ndarray:
    """tiles.landscape.SIN256's first quarter and its top, which give the rest."""
    q = landscape.SIN256[:65]
    half = np.concatenate([q[:-1], q[:0:-1]])
    assert (np.concatenate([half, -half]) == landscape.SIN256).all()
    return _halves(q)


def _words(name: str, values) -> tuple[str, str]:
    """A table of words: its declaration, and its definition. Volatile, so that GCC reads the word as it was written: a part of one
    it would load as a byte or a half, from its big-endian place (aeon.openrisc)."""
    a = np.asarray(values).reshape(-1)
    head = f"const volatile unsigned int {name}[{len(a)}]"
    return f"extern {head};", f"{head} = {{" + ", ".join(
        f"{int(x) & 0xFFFFFFFF}u" for x in a
    ) + "};"


# ---------------------------------------------------------------- chip.h


def defines() -> dict[str, int]:
    g, w = gait, worlds
    at, lists, n = layout()
    ripples = (
        max(9 * int(np.abs(landscape.SIN256).max()) >> 10, 0) + 1
    )  # px a row of the water shifts at most
    path = landscape.H - landscape.WATER  # rows the sun's path may cross
    lively = sum(
        1 << k for k in np.flatnonzero(palette.own_weight() != palette.ink_weight()).tolist()
    )
    slots = max(-(-(landscape.CW + 2 * ripples) // f[1][3]) for x in WORLDS for f in x.forests) + 3
    d = {
        "COUNT": len(WORLDS), "ROW": n, "HOT": at["COLD"], "NINKS": w.NINKS,
        "FIXED": live.FIXED, "LIVE": live.LIVE, "WORTH": live.WORTH, "CLAIMS": live.CLAIMS, "WEIGHED": live.WEIGHED,
        "LIVELY_LOW": lively & 0xFFFFFFFF, "LIVELY_HIGH": lively >> 32,
        "FURTHEST": 4095 * int(palette.ink_weight()[live.PASSING]),
        "COST_WORDS": COST_WORDS, "NEAR_WORDS": NEAR_WORDS,
        "PLACE": w.L_PLACE, "TWIG": w.L_TWIG, "DRIFTS": w.L_DRIFT, "CURTAIN": w.L_AURORA, "PATCH": w.L_PATCH, "EDGE": landscape.L_EDGE,
        "CLOUDS": w.CLOUDS, "PUFFS": len(w.PUFFS), "FLOOR": w.FLOOR, "WHITE": w.WHITE, "SNOWY": w.SNOWY, "DRIFT": w.DRIFT, "SPECKS": w.SPECKS,
        "SWAYS": w.SWAYS, "HALO": w.HALO, "FAR_OFF": w.FAR_OFF, "FROST": w.FROST, "SATED": w.SATED, "STATE_PX": w.STATE_PX, "OWN": w.OWN,
        "PATH_DASHES": w.PATH_DASHES, "PATH_FADES": w.PATH_FADES, "PATH_ENDS": w.PATH_ENDS, "PATH_CLEAR": w.PATH_CLEAR,
        "PATH_REACH": 8 + path // 4 + 2 * ripples + w.PATH_CLEAR, "RIPPLES": ripples,
        "TREE_SLOTS": slots, "WILTS": landscape.WILTS,
        "STRIDE": STRIDE, "SKIN_BYTES": SKIN_BYTES, "SKIN_WORDS": len(_skin(SKINS[0])), "PUFF_INKS": len(SKINS), "SEED_INKS": len(SKINS) + 1,
        "POSE_SEED": w.P["seed"], "POSE_PUFF_SMALL": w.P["puff_small"], "POSE_PUFF_BIG": w.P["puff_big"],
        "SMALL": eco.SMALL, "LARGE": eco.LARGE, "HUNTER": eco.HUNTER, "FLYER": eco.FLYER,
        "GRAZE": eco.GRAZE, "FLEE": eco.FLEE, "REST": eco.REST, "HUNT": eco.HUNT, "CAUGHT": eco.CAUGHT,
        "EDGE_LEFT": eco.COVER << 16, "EDGE_RIGHT": (eco.W - eco.COVER) << 16,
    }  # fmt: skip
    d |= {f"I_{name}": w.I[name] for name in ("AURORA_LIT", "AURORA_DARK", "LEAF_LIT")}
    d |= {f"A_{name}": k for name, k in at.items() if name != "COLD"}
    d |= {f"MOST_{name}": lists[name][0] for name in lists if name not in ("FALL", "PARTS")}
    d |= {f"SIZE_{name}": lists[name][1] for name in lists}
    d |= {f"SKIN_{name}": k for k, name in enumerate(SKIN_FIELDS) if name != "EATS1"}
    out = {f"WORLD_{k}": v for k, v in d.items()}
    acts = ("STAND", "EAT", "LIE", "CROUCH", "STRIKE", "PUFF", "GONE")
    numbers = ("U", "EASE", "MOST", "NUDGE", "HURRY_LAG", "CONTENT_LAG", "FAR", "ENTERS", "SURE", "STALKS", "PUFFS", "STRIKES", "CHEWS",
               "LOOKS", "BEATS", "GLIDES", "FRAME_PX")  # fmt: skip
    out |= {f"GAIT_{name}": getattr(g, name) for name in (*acts, *numbers)}
    mask = lambda those: sum(1 << k for k in those)
    out |= {"GAIT_TO_RUN": mask(skins.TO_RUN), "GAIT_TO_WALK": mask(skins.TO_WALK)}
    assert g.BYTES == 6 and light.LQ == 14
    return out


def c_source() -> list[str]:
    """The tables, once in the program: worlds_tables.c asks for what they hold (WORLD_TABLES), the files that read them see
    only their names."""
    tables = _tables()
    return [*(d for d, _ in tables), "#ifdef WORLD_TABLES", *(t for _, t in tables), "#endif"]


def _tables() -> list[tuple[str, str]]:
    groups = [_groups(palette.world_groups(n)) for n in NAMES]
    every = lambda key: np.concatenate([g[key].reshape(-1) for g in groups])
    return [
        _words("world_art", np.concatenate([_halves(art(w)) for w in WORLDS])),
        _words("world_colours", np.concatenate([_colours(w).reshape(-1) for w in WORLDS])),
        _words("world_tint", _tint()),
        *(
            _words(f"world_{k}", every(k))
            for k in ("inks", "near", "cost", "dist", "akin", "candidates")
        ),
        _words("world_own", _own()),
        _words(
            "world_puffs", [x & 0x3FF | (y & 0x3FF) << 10 | r << 20 for x, y, r in worlds.PUFFS]
        ),
        _words("world_skins", np.concatenate([_skin(s) for s in SKINS])),
        _words("world_sprite_inks", _triples()),
        _words("world_poses", [_pose(k) for k in range(len(worlds.POSE_ROWS))]),
        _words("world_pose_rows", [x for p in worlds.POSE_ROWS for x in pose_words(p)]),
        _words("world_sine", _sine()),
    ]
