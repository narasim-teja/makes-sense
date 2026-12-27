"""What each of the model's worlds looks like: the rows tiles.worlds draws from. A colour is one for the year or four, for winter,
spring, summer and autumn (at noon); a sky's are by light: night, twilight, day, and night rain.
"""

import numpy as np

from .landscape import (
    ALPS,
    BASE,
    FAR_RANGE,
    FORESTS,
    L_BAND,
    L_FAR,
    L_GULLY,
    L_HAZE,
    L_SNOW,
    L_TREES_FAR,
    WATER,
    Far,
    Mark,
    Swell,
)
from .light import hexc, mixc
from .skins import (  # fmt: skip
    BIRD_SKIN,
    CRAB_SKIN,
    DEER_SKIN,
    FOX_SKIN,
    GULL_SKIN,
    HARE_SKIN,
    ORYX_SKIN,
    SEAL_SKIN,
)
from .worlds import (
    BODY,
    INKS,
    LIT,
    SCENE,
    SECOND,
    TINT,
    WOOD,
    Blob,
    Cone,
    Frond,
    Shape,
    Stem,
    World,
)

# ---- the plants' shapes

PINE = Shape((Cone(),), 14, 72)
# The pine that grows on the land, all in the inks of the wood and of the second leaf: those a world may keep green while the
# leaves of its bushes turn (LEAF, LEAF_DARK).
FIR = Shape(
    (
        Stem(0, 0, 256, 46, taper=240, body=WOOD, lit=SECOND),
        *(
            Frond(0, y, side * reach, 0, 26, 13, taper=210, body=WOOD, lit=SECOND)
            for y, reach in ((44, 66), (108, 50), (168, 34))
            for side in (-1, 1)
        ),
    ), 14, 72,
)  # fmt: skip
BIRCH = Shape(
    (
        Stem(0, 0, 170, 7, taper=90),
        Stem(0, 90, 190, 4, lean=70, taper=120),
        Stem(0, 80, 180, 4, lean=-70, taper=120),
        Blob(0, 200, 56, 52, 60), Blob(-44, 160, 46, 40, 60), Blob(44, 156, 48, 42, 60), Blob(4, 140, 44, 34, 60),
    ), 14, 54,
)  # fmt: skip
SAGUARO = Shape(
    (
        Frond(0, 112, -52, 0, 0, 12, taper=0, lit=BODY), Stem(-52, 106, 196, 13, body=BODY, lit=LIT),
        Frond(0, 84, 50, 0, 0, 12, taper=0, lit=BODY), Stem(50, 78, 158, 12, body=BODY, lit=LIT),
        Stem(0, 0, 256, 19, body=BODY, lit=LIT, ribbed=True),
    ), 12, 56,
)  # fmt: skip


def _palm(lean: int, bow: int) -> Shape:
    top = lean + bow
    crown = (
        (-120, 40, 140),
        (118, 46, 140),
        (-104, 96, 130),
        (100, 100, 124),
        (-66, 104, 60),
        (60, 108, 62),
    )
    return Shape(
        (
            Stem(0, 0, 216, 7, lean=lean, bow=bow, taper=100),
            *(Frond((top * 216) >> 8, 212, reach, rise, drop, 9, combed=True) for reach, rise, drop in crown),
        ), 14, 62,
    )  # fmt: skip


PALM = _palm(16, 44)
# three rounds of leaves, the middle one behind: one alone, lit in its middle, is a ring
BUSH = Shape(
    (Blob(4, 158, 104, 98, 44), Blob(-84, 84, 100, 84, 44), Blob(80, 78, 104, 78, 44)), 7, 15
)
AGAVE = Shape(
    tuple(
        Stem(0, 0, high, 16, lean=lean, taper=230, body=BODY, lit=lit)
        for lean, high, lit in ((-200, 150, BODY), (200, 150, LIT), (-110, 210, BODY), (112, 204, LIT), (-34, 250, BODY), (36, 244, LIT))
    ), 6, 12,
)  # fmt: skip

# the tufts of a meadow, in clumps with plain ground between: where an animal stands the ground is as in any clearing
MEADOW_TURF = (16, 208, 28, 212)

# ---- the far lands

MESA = Far(
    fall=((0, 0), (19, 0), (21, 14), (24, 18), (32, 32)), rough=(1, 1), shear=0, turn=3,
    marks=(
        Mark(L_BAND, 0, 0, 16, 7, 150, "ROCK_GULLY", None), Mark(L_GULLY, 12, 0, 0, 6, 196, "ROCK_DARK", None),
        Mark(L_BAND, 0, 0, 16, 7, 190, None, "ROCK_DARK_H"),
    ),
    haze=(98, 36, 42), cap=(0, 0, 0),
)  # fmt: skip
STACK = Far(
    fall=((0, 0), (16, 2), (24, 9), (29, 19), (32, 32)), cap=(0, 0, 0), foot=WATER + 2, rough=(2, 3), shear=5, turn=4, wander=3,
    marks=(Mark(L_GULLY, 12, 0, 0, 6, 170, "ROCK_GULLY", None),
           Mark(L_SNOW, 48, 0, 0, 7, -20, "FOREST_MID", "FOREST_FAR", 26)),
)  # fmt: skip
DOME = Far(
    fall=((0, 0), (8, 2), (16, 8), (24, 18), (32, 32)), foot=BASE + 10, rough=(1, 2), shear=6, turn=64, cap=(0, 0, 0),
)  # fmt: skip


def _framed(shape, *places):
    return tuple((shape, *p) for p in places)


_PINES = _framed(PINE, (20, 266, 176), (50, 268, 104), (462, 266, 186), (434, 268, 92))

# ---- the colours

SKIES = {
    "mountain": (
        "#0c1030 #111845 #17215a #1d2b6b #243678 #2b4282 #30498a", "#6f7fc0 #8a80bc #b884b0 #d98aa0 #ee9a90 #f6b098 #f9c8a0",
        "#4f8fd0 #62a0d8 #78b0dd #8ec0e0 #a6cfe2 #bcdbe2 #cfe4e0", "#10191f #131e25 #17242b #1b2a31 #1f3036 #23353b #273a40"),
    "desert": (
        "#0b0d2c #100f37 #171343 #20184e #2a1f59 #352763 #41306c", "#4b4a8e #75509a #a65a98 #d4688c #ec7d74 #f9a163 #ffc868",
        "#3f8ccc #5a9fd2 #7ab2d6 #9cc4d6 #bfd4d0 #dcdfc4 #efe4bc", "#1b1720 #211b23 #282027 #2f262a #372d2e #3f3432 #483c36"),
    "island": (
        "#07133a #0a1a46 #0e2252 #132b5e #19356a #203f75 #284a80", "#4868ae #6a70b2 #967fb4 #c68cac #e69c9c #f6b690 #fcd28e",
        "#2f8fd6 #45a0dd #5fb2e2 #7dc4e6 #9dd4e8 #bce3e8 #d8efe6", "#0c1c24 #10232c #142a34 #19323b #1e3a42 #244249 #2a4a50"),
    "snowfield": (
        "#050a24 #07102d #0a1737 #0d1f41 #11284b #163154 #1b3b5d", "#5c6cac #7c7ab2 #a088b4 #c49ab4 #deaeb2 #efc2b2 #f8d6b8",
        "#7fa6cc #90b2d2 #a1bed8 #b2cade #c3d5e2 #d3dfe6 #e2e8ea", "#1a222b #1f2831 #252e37 #2b353e #323c45 #39434c #414b54"),
}  # fmt: skip
LIGHTS = {  # the same sun, moon, stars, snow and rain over all of them; night, twilight, day, night rain
    "SUN": "#f2f4e6 #fbf4b6 #fffbe0 #3a5050", "MOON_SHADE": "#c0c6cc #d0c8b8 #d0d4d0 #344848",
    "STAR_A": "#ffffff #ffffff #ffffff #2c3a42", "STAR_B": "#9aa4d0 #9aa4d0 #9aa4d0 #26343c",
    "SNOW_LIT": "#8298ca #f8d2d8 #fafcff #5c6c7c", "SNOW_DARK": "#64799f #b4a4cc #c4d2e6 #3e4c5e",
    "WATER_GLINT": "#c8d6f0 #ffd8b8 #f2fbff #4a6068", "RAIN": "#6070a0 #e0c0c8 #c8d8e6 #6a8a92",
    "AURORA_LIT": "#58e0a4 #58e0a4 #58e0a4 #58e0a4", "AURORA_DARK": "#22707c #22707c #22707c #22707c",
}  # fmt: skip
_GLOW = ("#5768a8", "#ffe0a8", "#f2f8f4", "#2c4044")
_CLOUD_LIT = ("#3b4a86", "#fcd6ba", "#ffffff", "#34444c")
_STORM_LIT = ("#263266", "#d292aa", "#c8d6e4", "#25323a")

COMMON = {  # what every world has unless it says otherwise
    "FAR_RANGE": "#8ea6c4", "ROCK_LIT": "#a9a4c4", "ROCK_DARK": "#6e7098", "ROCK_GULLY": "#5e6088", "HAZE": "#9cb4cc",
    "FOREST_FAR": "#4e6e80 #56807c #4e6e80 #5a7476", "FOREST_MID": "#3a5a5c #2f5f4c #2f5a4e #355a4a", "PINE": "#173a30",
    "PINE_RIM": "#5f8f78 #6aa86a #5f9a6a #629662",  "BARK": "#ece8de", "WATER_ROCK": "#5c7ea8", "WATER_DARK": "#2c6478", "WATER": "#2e6a9a",
    "GRASS": "#9a9468 #66ab4c #5a9e4a #a8944a", "GRASS_LIT": "#b8b07e #a2d662 #8cc75a #cfb45a", "GRASS_DARK": "#7c7a56 #45883e #3f7e40 #83703a",
    "DRY": "#a89a68 #9aa850 #98a04e #b4843e", "LEAF": "#8a9080 #8ccc58 #6fb04a #e79a34", "LEAF_DARK": "#566860 #3a7c40 #2f6e3a #a8502a",
    "LEAF_LIT": "#a4aa9c #f7b6cc #a4d864 #d8482e", "WILT": "#7a6448", "BLOOM_RED": "#f0566a", "BLOOM_GOLD": "#fbd04a", 
     "WHITE": "#fff6ea", "DARK": "#33231b",
    "FUR": "#b8a48c #d2b48c #d2b48c #dcbc90", "BIG": "#a87850 #c68250 #c68250 #ba7a4c", "HUNTER": "#f07c36",
}  # fmt: skip
LANDS = {
    "mountain": {"LEAF_LIT": "#5f8f78 #6aa86a #5f9a6a #629662", "DARK": "#1f2c27", "GRASS_FAR": "#4c6e66 #44745a #41705a #4c6e52",
                 "WATER_ROCK": "#86a2c4"},  # as pale as the sky beside it: a gap between the peaks shows in one dip of the lake alone
    "desert": {
        "FAR_RANGE": "#cba088", "ROCK_LIT": "#d98a5c", "ROCK_DARK": "#9c5648", "ROCK_GULLY": "#c06f4c", "ROCK_DARK_H": "#a8604e",
        "HAZE": "#d3a67e", "FOREST_FAR": "#d0a674", "FOREST_MID": "#b08a5c", "PINE": "#2f5a42", "PINE_RIM": "#7fae6a", "WATER_ROCK": "#b4bba9", "WATER_DARK": "#4a8a8a", "WATER": "#3f8a98",
        "GRASS": "#d6b27a #dcb876 #e0b470 #d8ac70", "GRASS_LIT": "#ecd09a #f2d692 #f4d088 #eec88a", "GRASS_DARK": "#bc9462 #c49a60 #c2905a #b88a58",
        "DRY": "#cba268 #cda868 #d2a262 #ca9a62", "LEAF": "#8aa868 #94c066 #8eb466 #9aa85c", "LEAF_DARK": "#4c7450 #4b8250 #4b7a50 #54704a",
        "LEAF_LIT": "#a4bc7c #f08ab0 #a8c878 #b4b86c", "WILT": "#9a7448", "BLOOM_RED": "#e84a80", "FUR": "#8c5c3e", 
        "BIG": "#eeeae4", "DARK": "#2e3228",  "HUNTER": "#d84e18", "GRASS_FAR": "#d6ae78",
    },
    "island": {
        "FAR_RANGE": "#8fb6cc", "ROCK_LIT": "#93ad8c", "ROCK_DARK": "#5d7a74", "ROCK_GULLY": "#7d9a80", "ROCK_DARK_H": "#50706c", "HAZE": "#a8c8d4",
        "FOREST_FAR": "#2f6a54", "FOREST_MID": "#3f8a5c", "PINE": "#1f5a44", "PINE_RIM": "#74b85c",
        "WATER_ROCK": "#3f90ac", "WATER_DARK": "#23809a", "WATER": "#38a0c4",
        "GRASS": "#eed9a2", "GRASS_LIT": "#fbecc0", "GRASS_DARK": "#d4b67c", "DRY": "#e2ca90",
        "LEAF": "#6cb256 #7cc45a #74ba56 #80b450", "LEAF_DARK": "#2f7e48", "LEAF_LIT": "#92cc68 #a8dc70 #9ad46a #b0cc60", "WILT": "#a8843e",
        "BLOOM_RED": "#f0486e", "FUR": "#e04a34",  "BIG": "#6f6c74",  "HUNTER": "#b86a2c",
        "BIRD": "#dce6ec", "DARK": "#2c3630", "TRUNK": "#44302a",
    },
    "snowfield": {
        "FAR_RANGE": "#b4c4d6", "ROCK_LIT": "#dbe5ef #a8bcc0 #8aa8a4 #a0a6ac", "ROCK_DARK": "#a8bcd4 #9cb2c4 #5c8480 #9caabc",
        "ROCK_GULLY": "#c4d3e4 #bacad8 #729692 #bac4d2", 
        "HAZE": "#c4d2df #b8c8d0 #b0c4c8 #c0bcbc", "FOREST_FAR": "#8ba2b0 #7c9a9c #6a8c84 #8c8c80", "FOREST_MID": "#5a7680 #4c706c #40685c #48685e",
        "PINE": "#1c3a44", "PINE_RIM": "#5c8088 #5c8a7c #5c907c #6c8a78",
        "WATER_ROCK": "#a8bcd0", "WATER_DARK": "#5f8398", "WATER": "#6a90b0",
        "GRASS": "#8c8c78 #789058 #64884c #907658", "GRASS_LIT": "#a6a68e #96ac6c #86a662 #a88e66", "GRASS_DARK": "#707262 #5e7446 #4c6c3c #705c44",
        "DRY": "#948c70 #868c58 #74884e #987050", "LEAF": "#98a49c #98b868 #80a856 #dca03c", "LEAF_DARK": "#64787a #4c7850 #3f7048 #9c5834",
        "LEAF_LIT": "#b8c4c4 #b4d07c #9cc068 #e8b84c", "FUR": "#7c6c60 #b09c88 #b8a48e #b4a08c", "DARK": "#222c2e", "GRASS_FAR": "#66807e #58786e #4c7262 #5a6e60", "BIG": "#80624e #bc9676 #c8a282 #c49a78",
        "HUNTER": "#d06834 #dc7038 #dc7038 #e07438",
    },
}  # fmt: skip
# The far shore is near what stands on it, and an animal's dark near the pines': the row of cells the shore runs through holds the
# forest and the water too, and a deer's head at the near shore had no ink left there.
# inks of one colour, whatever they are of, so that a cell's four go further: the first of each is as the second
SAME = {
    "FUR_DARK": "DARK", "BIG_DARK": "DARK", "HUNTER_DARK": "DARK", "TRUNK": "DARK", "BIRD": "DARK", "BERRY": "BLOOM_RED",
    "BLOOM_CORE": "WHITE", "GRASS_FAR": "GRASS_LIT",
}  # fmt: skip
# How near the tufts' colours are to the ground's own: a cell that an animal stands in has no ink left for them, and a texture that
# stood out would be cut off round it in a block.
SOFT = {"GRASS_LIT": 0.4, "GRASS_DARK": 0.45, "DRY": 0.5}
# How much of the water's own colour is in what it shows of the sky, by light, and of the land: it is one lake, not a picture of
# what stands over it cut out of others.
_WATERS = (0.7, 0.8, 0.7, 0.7)
_SHOWN = {"WATER_ROCK": 0.65, "WATER_DARK": 0.45}


def _four(text: str):
    c = [hexc(h) for h in text.split()]
    return c * 4 if len(c) == 1 else c


def colour(name: str) -> np.ndarray:
    """A world's World.colour."""
    skies = [[hexc(h) for h in s.split()] for s in SKIES[name]]
    noon = {k: _four(v) for k, v in {**COMMON, **LANDS[name]}.items()}
    noon.setdefault(
        "ROCK_LIT_H",
        [mixc(a, b, 0.45) for a, b in zip(noon["ROCK_LIT"], noon["HAZE"], strict=True)],
    )
    noon.setdefault(
        "ROCK_DARK_H",
        [mixc(a, b, 0.45) for a, b in zip(noon["ROCK_DARK"], noon["HAZE"], strict=True)],
    )
    noon |= {k: [hexc(h) for h in v.split()] for k, v in LIGHTS.items()}
    lights = range(4)
    noon |= {f"SKY{b}": [skies[k][b] for k in lights] for b in range(7)}
    # one ring round the sun: with two, a cell at its edge would need the sun, both rings and the sky's two bands
    noon["GLOW1"] = noon["GLOW2"] = [mixc(skies[k][3], hexc(_GLOW[k]), 0.35) for k in lights]
    for ink, near in SOFT.items():
        noon[ink] = [mixc(a, b, near) for a, b in zip(noon[ink], noon["GRASS"], strict=True)]
    noon["CLOUD_LIT"] = [mixc(hexc(_CLOUD_LIT[k]), skies[k][6], 0.2) for k in lights]
    noon["STORM_LIT"] = [mixc(hexc(_STORM_LIT[k]), skies[k][4], 0.3) for k in lights]
    for ink, own in _SHOWN.items():
        noon[ink] = [mixc(a, b, own) for a, b in zip(noon[ink], noon["WATER"], strict=True)]
    water = [
        [(c * m) // 256 + a for c, m, a in zip(noon["WATER"][2], tint[:3], tint[3:], strict=True)]
        for tint in TINT[SCENE].tolist()
    ]
    noon["WATER_SKY"] = [mixc(skies[k][5], water[k], _WATERS[k]) for k in lights]
    noon["WATER_STREAK"] = [
        mixc(noon["WATER_SKY"][k], noon["WATER_GLINT"][k], 0.35) for k in lights
    ]
    for ink, other in SAME.items():
        noon.setdefault(ink, noon[other])
    return np.array([noon[n] for n in INKS], np.int64)


# ---- the worlds

WORLDS = {w.name: w for w in (
    World(
        "mountain",
        peaks=((200, 120, 24, 14, 160), (70, 40, 74, 24, 110), (150, 30, 92, 16, 84), (360, 40, 62, 20, 100), (440, 40, 78, 20, 110)),
        far=ALPS, snowed=(150, 80, 20), behind=(FAR_RANGE,), before=(), forests=FORESTS, shore=3, aurora=(),
        turf=MEADOW_TURF, blades=("PINE", "GRASS_DARK"), tree=FIR, wood="PINE", shrub=BUSH, berries="BERRY", frame=_PINES,
        skins=(HARE_SKIN, DEER_SKIN, FOX_SKIN, BIRD_SKIN), colour=colour("mountain"), clear=26,
    ),
    World(
        "desert",
        peaks=((90, 50, 52, 14, 92), (290, 40, 74, 14, 62), (400, 40, 42, 14, 82), (205, 30, 104, 12, 70)),
        far=MESA, snowed=(40, 60, 0), behind=(Swell(L_FAR, 128, 20, 6, "FAR_RANGE"),),
        before=(Swell(L_HAZE, 145, 14, 7, "FOREST_FAR"),), forests=(), shore=3, aurora=(),
        turf=(5, 96, 36, 214), blades=("LEAF_DARK", "GRASS_DARK"), tree=SAGUARO, wood="TRUNK", shrub=AGAVE, berries="LEAF",
        frame=_framed(SAGUARO, (28, 268, 126), (66, 270, 62), (454, 268, 104), (418, 270, 48)),
        skins=(HARE_SKIN, ORYX_SKIN, FOX_SKIN, BIRD_SKIN), colour=colour("desert"), clear=0,
    ),
    World(
        "island",
        peaks=((120, 40, 88, 14, 56), (180, 30, 114, 10, 34), (330, 50, 66, 16, 72), (400, 30, 106, 12, 40)),
        far=STACK, snowed=(60, 60, 0), behind=(), before=(), forests=(), shore=0, aurora=(),
        turf=(6, 120, 32, 218), blades=("LEAF_DARK", "GRASS_DARK"), tree=PALM, wood="TRUNK", shrub=BUSH, berries="BLOOM_RED",
        frame=_framed(PALM, (30, 270, 150), (8, 270, 104), (454, 270, 128), (474, 270, 92)),
        skins=(CRAB_SKIN, SEAL_SKIN, FOX_SKIN, GULL_SKIN), colour=colour("island"), clear=102,
    ),
    World(
        "snowfield",
        peaks=((60, 40, 86, 12, 170), (230, 50, 66, 14, 190), (410, 40, 80, 12, 170)),
        far=DOME, snowed=(256, 200, -1), behind=(FAR_RANGE,),
        before=(Swell(L_HAZE, 140, 34, 6, "ROCK_GULLY"), Swell(L_BAND, 147, 28, 6, "ROCK_DARK")), forests=((L_TREES_FAR, (147, 7, 9, 7), WATER - 3, "FOREST_MID"),),
        shore=3, aurora=((46, 20, 13, 26, "AURORA_DARK"), (38, 20, 13, 14, "AURORA_LIT")),
        turf=MEADOW_TURF, blades=("GRASS_DARK", "GRASS_DARK"), tree=BIRCH, wood="BARK", shrub=BUSH, berries="BERRY", frame=_PINES,
        skins=(HARE_SKIN, DEER_SKIN, FOX_SKIN, BIRD_SKIN), colour=colour("snowfield"), clear=52,
    ),
)}  # fmt: skip
