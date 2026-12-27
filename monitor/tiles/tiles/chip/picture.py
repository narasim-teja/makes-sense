"""What the C that draws the worlds needs besides the worlds themselves (tiles.chip.tables): the canvas's glyph codes, and the
constants of tiles.landscape, tiles.light and tiles.canvas, as chip.h carries them (its LANDSCAPE_ names)."""

import numpy as np

from .. import canvas, garden, landscape, light


def runs(codes: tuple[int, ...]) -> list[tuple[int, int]]:
    """The codes as runs of consecutive even codes: (first, count) each."""
    out: list[tuple[int, int]] = []
    for c in codes:
        if out and c == out[-1][0] + 2 * out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((c, 1))
    return out


# the noise layers and the inks the C names
LAYERS = ("RIDGE", "RIDGE2", "SNOW", "SNOW2", "HAZE", "STAR", "STREAK", "CLUMP", "BLADE", "RAIN", "JAG", "LANE", "SEED", "DRY")  # fmt: skip
INKS = (
    "SKY0", "STAR_A", "STAR_B", "GLOW1", "GLOW2", "SUN", "MOON_SHADE", "CLOUD_LIT", "STORM_LIT", "ROCK_LIT",
    "ROCK_DARK", "ROCK_LIT_H", "ROCK_DARK_H", "SNOW_LIT", "SNOW_DARK", "HAZE", "WATER_SKY", "WATER_ROCK", "WATER_DARK",
    "WATER_STREAK", "WATER_GLINT", "GRASS", "GRASS_LIT", "GRASS_DARK", "GRASS_FAR", "DRY", "PINE", "PINE_RIM", "TRUNK", "LEAF",
    "LEAF_DARK", "WILT", "BLOOM_RED", "BLOOM_GOLD", "BLOOM_CORE", "RAIN",
)  # fmt: skip


def defines(codes: tuple[int, ...]) -> dict[str, int]:
    v = landscape
    return {
        "LANDSCAPE_W": v.W, "LANDSCAPE_H": v.H, "LANDSCAPE_CW": v.CW, "LANDSCAPE_CH": v.CH, "LANDSCAPE_COLS": v.COLS, "LANDSCAPE_ROWS": v.ROWS,
        "LANDSCAPE_CELLS": canvas.CELLS, "LANDSCAPE_NCOLS": garden.COLS, "LANDSCAPE_Q": v.Q, "LANDSCAPE_LQ": light.LQ,
        "LANDSCAPE_GROUPS": canvas.GROUPS, "LANDSCAPE_PER": canvas.PER, "LANDSCAPE_GLYPH_BYTES": canvas.GLYPH_BYTES,
        "LANDSCAPE_NCODES": len(codes), "LANDSCAPE_NRUNS": len(runs(codes)),
        "LANDSCAPE_GRASS": garden.GRASS, "LANDSCAPE_FLOWER": garden.FLOWER, "LANDSCAPE_BUSH": garden.BUSH, "LANDSCAPE_TREE": garden.TREE,
        "LANDSCAPE_NLANES": len(v.LANES), "LANDSCAPE_FLOCK": len(v.FLOCK), "LANDSCAPE_FLOWER_HEADS": len(v.FLOWER_HEADS),
        **{f"LANDSCAPE_{n}": getattr(v, n) for n in (
            "WATER", "BASE", "OFF", "SKY_BANDS", "SKY_STEP", "SKY_DITHER", "HORIZON", "SUN_ARC", "STARS", "MEADOW", "HALO_IN", "TEX_W", "TEX_H", "MOIST_STEP", "NEAR_ROWS", "RAIN_BEAT", "LAKE_BEAT", "GLIDE_ONE", "FLICKER_MS", "LANDED",
            "SEED_FLIGHT", "SEED_WAIT", "SEED_FAR", "SEED_HIGH", "LANE_BIRDS", "LANE_AIR", "SPRITES",
        )},
        **{f"LANDSCAPE_L_{n}": getattr(v, f"L_{n}") for n in LAYERS},
        **{f"LANDSCAPE_I_{n}": v.I[n] for n in INKS},
    }  # fmt: skip


def _array(name: str, ctype: str, values) -> str:
    a = np.asarray(values).reshape(-1)
    return f"static const {ctype} {name}[{len(a)}] = {{" + ", ".join(str(int(x)) for x in a) + "};"


def c_source(codes: tuple[int, ...]) -> list[str]:
    r = runs(codes)
    return [
        _array("landscape_run_first", "unsigned short", [f for f, _ in r]),
        _array("landscape_run_count", "unsigned short", [n for _, n in r]),
        _array("landscape_hop", "unsigned char", landscape.HOP),
        _array("landscape_lanes", "signed char", landscape.LANES),
        _array("landscape_flock", "signed char", landscape.FLOCK),
        _array("landscape_heads", "signed char", landscape.FLOWER_HEADS),
    ]
