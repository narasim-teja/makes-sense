/* The ground, the plants' places and a tree's outline (tiles.landscape), for worlds.c and worlds_front.c. Before including it a file
   has landscape_arith.h and worlds.h. */
#pragma once

SHARED s32 ground_line(const struct landscape_view *v, s32 x) {
    s32 xc = imax(x - 3, 0), c0 = imin(div6(xc), SV(NCOLS) - 1), c1 = imin(c0 + 1, SV(NCOLS) - 1);
    s32 f = xc - 6 * c0, a = v->ground[c0], b = v->ground[c1];
    return a + (((b - a) * f * 171) >> 10);
}

/* how far column c's seed has come, 0..256 (256: landed), or -1 while it waits (tiles.landscape.flight) */
SHARED s32 flight(const struct landscape_view *v, u32 c) {
    if (!v->sprouted || v->sprouted[c] == LANDSCAPE_LANDED) return 256;
    s32 since = (s32)v->sprouted[c] - (s32)(hash3(v->seed, LANDSCAPE_L_SEED, c) >> 29) * SV(SEED_WAIT);
    return since < 0 ? -1 : imin(256, (since * 256) / SV(SEED_FLIGHT));
}

/* the row column c's plant stands on, or -1: no plant, or its ground is under the lake (tiles.landscape.plant_place) */
SHARED s32 plant_base(const struct landscape_view *v, s32 c, s32 *lane) {
    s32 kind = (s32)eco_kind((u32)c), ground = ground_line(v, 6 * c + 3);
    if (kind == 0 || ground > v->water) return -1;
    *lane = kind == SV(TREE) ? 0 : ((s32)(hash3(v->seed, LANDSCAPE_L_LANE, (u32)c) >> 24) * 3) >> 8;
    return ground + landscape_lanes[*lane];
}

/* a pine of height h at (cx, base), its width on row y (2**-4 px, plus 4: what dx * 16 is held to); inv = 65536 / h */
SHARED s32 cone_width(s32 y, s32 base, s32 h, s32 inv, s32 tiers, s32 hw16, u32 seed) {
    s32 dy = y - (base - h);
    if (dy < 0 || y > base) return -1;
    s32 rq = (dy * inv) >> 8, t = (rq * tiers) & 255;
    s32 width = (((hw16 * (20 + ((236 * rq) >> 8))) >> 8) * (128 + (t >> 1))) >> 8;
    if (rq > 13) width += ((s32)(hash3(seed, LANDSCAPE_L_JAG, (u32)(y + OFF)) >> 30) - 1) * 16;
    return width + 4;
}
