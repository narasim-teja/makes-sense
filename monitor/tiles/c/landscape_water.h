/* The sun's disc and the water's movement (tiles.landscape), for worlds.c and worlds_back.c. Before including it a file has
   landscape_arith.h and worlds.h. */
#pragma once

/* the sun or moon (its dark part too) */
SHARED u32 sun_ink(const struct landscape_view *v, s32 x, s32 y) {
    s32 dx = x - v->sx, dy = y - v->sy;
    if (dx * dx + dy * dy >= v->sun2) return NONE;
    if (v->moon) {
        s32 ax = dx - ((v->sr * 7) >> 4), ay = dy + (v->sr >> 2);
        if (!(ax * ax + ay * ay < v->moon2)) return I(MOON_SHADE);
    }
    return I(SUN);
}

/* the water's time on row y (tiles.landscape.lake_clock) */
SHARED u32 lake_clock(const struct landscape_view *v, s32 y) { return (v->t + (((u32)y * 3641) >> 16)) / LANDSCAPE_LAKE_BEAT; }

/* the water's shift on the picture's row y, dy rows below its surface: the same along the row, so kept from one pixel
   to the next */
SHARED s32 ripple(const struct landscape_view *v, s32 dy, s32 y) {
    static u32 of; /* starts as dy 0 at turn 0, whose shift is 0 */
    static s8 shift;
    u32 turn = ((u32)dy * 37 + lake_clock(v, y) * 11) & 255, key = turn << 16 | (u32)dy;
    if (key != of) of = key, shift = (s8)((SIN256(turn) * clampi(div9(dy * 2), 1, 9)) >> 10); /* dy * 4 / 18 */
    return shift;
}

SHARED u32 reflect(u32 ink) { /* tiles.landscape.REFLECT: what an ink of the scenery becomes on the water */
    if (ink <= I(STORM_LIT)) return ink == I(SUN) ? I(WATER_GLINT) : I(WATER_SKY);
    return ink <= I(HAZE) ? I(WATER_ROCK) : I(WATER_DARK);
}

/* the row the lake's row y reflects: the far, compressed */
SHARED s32 mirrored(s32 y) { return clampi(2 * SV(WATER) - 1 - y - ((y - SV(WATER)) >> 2), 0, SV(WATER) - 1); }
