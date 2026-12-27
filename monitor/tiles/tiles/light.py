"""The light: the colour of every ink at a moment, from the time of day and the rain.

Each ink has four key colours, night, twilight, day and night rain (tiles.worlds.keys); a frame's colour is night to day by the
daylight, toward twilight near sunrise and sunset, toward overcast (night rain to a greyed day) by the rain. Integers at
2**14, so the chip computes the same palette. What moves between the world's steps is here, by the frame: stars twinkle
(STAR_A and STAR_B trade places) and the water shimmers (its streaks and glints lean toward each other and back).
"""

import numpy as np

from .landscape import ONE, I, Q

LQ = 14
LONE = 1 << LQ


def hexc(h):
    h = h.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


def mixc(a, b, t):
    return [round(x + (y - x) * t) for x, y in zip(a, b)]


def colours(light: int, rain_q24: int, frame: int, keys: np.ndarray) -> np.ndarray:
    """Every ink's colour (inks x 3, 0..255) at a daylight (2**14), a rain (Q24) and a flicker count, from its keys (inks x 4 x 3)."""
    night, twi, day, wet = (keys[:, k] for k in range(4))
    clear = night + (((day - night) * light) >> LQ)
    tw = (
        max(0, LONE - 3 * abs(light - (LONE >> 1))) * 14
    ) >> 4  # twilight's pull, 0.875 with the sun on the horizon
    clear = clear + (((twi - clear) * tw) >> LQ)
    grey_day = wet + (((day - wet) * 7373) >> LQ)  # 0.45 of the way from night rain to day
    over = wet + (((grey_day - wet) * light) >> LQ)
    r = (
        min(LONE, max(0, ((rain_q24 - (ONE >> 2)) >> (Q - LQ)) * 16 // 7))
        if rain_q24 > (ONE >> 2)
        else 0
    )
    out = clear + (((over - clear) * r) >> LQ)
    if (frame >> 2) & 1:  # stars trade places every 4 frames
        out[[I["STAR_A"], I["STAR_B"]]] = out[[I["STAR_B"], I["STAR_A"]]]
    s = SHIMMER[frame & 3]  # eighths
    streak, glint = out[I["WATER_STREAK"]].copy(), out[I["WATER_GLINT"]].copy()
    out[I["WATER_STREAK"]] = streak + (((glint - streak) * s) >> 3)
    out[I["WATER_GLINT"]] = glint - (((glint - streak) * s) >> 3)
    return np.clip(out, 0, 255)


SHIMMER = (0, 1, 2, 1)
