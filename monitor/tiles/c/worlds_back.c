/* The worlds' background, a row of a cell at a time: sky, aurora, clouds, far lands, forests, the lake with all that upside
   down, the ground with its snow (tiles.worlds.scenery, lake_part, turf_part, snow_part, and tiles.landscape's layers under them;
   tests/test_chip_worlds.py holds every pixel equal).

   A row is found front to back: a layer writes only where nothing before it has, and the row ends when it is full. What the
   rows of a cell share (lines, heights, by px across) is made once for the cell, when a row first asks (scenery_window,
   land_window), what a land's rows share once a land (back_land). */
#include "worlds.h"

#define MEMOS (WORLD_MOST_MARKS + 4) /* each mark's noise, the massif's two of snow, any line's, and a slope's second */
#include "landscape_arith.h"
#include "landscape_water.h"

#define CAP_NOISE WORLD_MOST_MARKS
#define LINE_NOISE (WORLD_MOST_MARKS + 2)

static u8 peaks; /* how many this land has */

/* ------------------------------------------------------------------ a land, once */

/* the peaks as the pixels need them: x, half width, the height snow counts from, how far past the summit the light reaches */
static s16 peak_x[WORLD_MOST_PEAKS], peak_wide[WORLD_MOST_PEAKS], peak_high[WORLD_MOST_PEAKS], peak_lit[WORLD_MOST_PEAKS];

/* how far under its summit a peak's crest is d px out (tiles.landscape.fallen) */
static s32 fallen(s32 height, s32 d, s32 w) {
    s32 out = 0;
    for (s32 k = 0; k + 1 < COUNT_OF(FALL); k++) {
        const volatile s16 *at = ART_LIST(FALL, k);
        const s32 a = at[0], r = at[1], b = at[2], q = at[3];
        if (32 * d < a * w) break;
        const s32 along = imin(32 * d - a * w, (b - a) * w);
        out = (height * (r * (b - a) * w + (q - r) * along)) / (32 * (b - a) * w);
    }
    return out;
}

/* peak k's own top row over n px from x (tiles.landscape.slope) */
static void slope_of(u32 seed, s32 k, s32 x, s32 n, u8 *out) {
    const s32 px = peak_x[k], w = peak_wide[k], py = SV(BASE) - peak_high[k], foot = ART(FOOT), fine = ART(ROUGH), broad = art[WORLD_A_ROUGH + 1];
    memos[LINE_NOISE].i = memos[LINE_NOISE + 1].i = -1;
    for (s32 i = 0; i < n; i++, x++) {
        const s32 d = iabs(x - px), near = d * 3 >= w ? 256 : (d * 3 << 8) / w; /* past its foot, or its ridge's detail, no division */
        s32 top = d >= w ? foot : py + fallen(foot - py, d, w);
        top += ((noise_memo(&memos[LINE_NOISE], seed, LANDSCAPE_L_RIDGE, x * 16 + OFF * 16 + 999 * k, 7) - 128) * fine * near) >> 16;
        top += ((noise_memo(&memos[LINE_NOISE + 1], seed, LANDSCAPE_L_RIDGE2, x * 16 + OFF * 16 + 777 * k, 8) - 128) * broad * near) >> 16;
        out[i] = (u8)held(clampi(top, 0, 255));
    }
}

static void crest_of(u32 seed, u32 land) {
    const s32 turn = art_cold(land, WORLD_A_TURN), n = art_cold(land, WORLD_A_PEAKS - 1);
    peaks = (u8)held(n);
    for (s32 k = 0; k < n; k++) {
        const u32 at = WORLD_A_PEAKS + WORLD_SIZE_PEAKS * (u32)k;
#define PLACED(j, by) ((s32)((hash3(seed, WORLD_PLACE, 2 * (u32)k + (j)) >> 24) * (u32)art_cold(land, at + (by))) >> 8)
        const s32 px = art_cold(land, at) + PLACED(0, 1), py = art_cold(land, at + 2) + PLACED(1, 3), w = art_cold(land, at + 4);
#undef PLACED
        peak_x[k] = (s16)held(px), peak_wide[k] = (s16)held(w), peak_high[k] = (s16)held(SV(BASE) - py), peak_lit[k] = (s16)held((w * turn) >> 5);
    }
    for (s32 first = 0; first < W; first += SV(CW)) { /* a few px at a time: the peaks one after the other */
        u8 tops[LANDSCAPE_CW], its[LANDSCAPE_CW];
        for (s32 i = 0; i < SV(CW); i++) tops[i] = 255;
        for (s32 k = 0; k < n; k++) {
            slope_of(seed, k, first, SV(CW), its);
            for (s32 i = 0; i < SV(CW); i++)
                if (its[i] < tops[i]) tops[i] = its[i];
        }
        for (s32 i = 0; i < SV(CW); i++) {
            const s32 x = first + i;
            CREST[x] = tops[i];
            HAZED[x] = (u8)((noise(seed, LANDSCAPE_L_HAZE, x + OFF, 5) * 10) >> 8);
        }
    }
}

static void texture_of(u32 seed, u32 land) {
    const s32 across = art_cold(land, WORLD_A_TURF), down = art_cold(land, WORLD_A_TURF + 1);
    const s32 lit = art_cold(land, WORLD_A_TURF + 2), dark = art_cold(land, WORLD_A_TURF + 3);
    for (s32 ty = 0; ty < SV(TEX_H); ty++)
        for (s32 tx = 0; tx < SV(TEX_W); tx++) {
            s32 tuft = noise(seed, LANDSCAPE_L_CLUMP, tx * across + ty * down + OFF * 16, 5);
            s32 dry = noise(seed, LANDSCAPE_L_DRY, tx * 16 + (ty >> 1) * 464 + OFF * 16, 5);
            u32 passes = 0; /* it is dry where the moisture's step is under this many */
            while (passes < 3 && dry > 150 + ((SV(MOIST_STEP) * (s32)passes * 150) >> 8)) passes++;
            TURF[SV(TEX_W) * ty + tx] = (u8)((tuft > dark ? 2 : tuft < lit ? 1 : 0) | passes << 2);
            GRAIN[SV(TEX_W) * ty + tx] = (u8)noise(seed, LANDSCAPE_L_CLUMP, tx * 16 + ty * 208 + OFF * 16, 5);
        }
}

/* whether the massif is one ink on the water: rock, snow and haze are, and so are most lands' marks */
u8 back_plain;

static void plain_of(void) {
    back_plain = 1;
    for (s32 k = 0; k < COUNT_OF(MARKS); k++)
        for (u32 side = 6; side < 8; side++) {
            const s32 ink = ART_LIST(MARKS, k)[side];
            if (ink >= 0 && reflect((u32)ink) != I(WATER_ROCK)) back_plain = 0;
        }
}

/* the noise of the snow's patches at its lattice's points, those of the last cells kept */
static u16 patch_at[16];
static u8 patch_is[16];

void back_land(const struct landscape_view *v, u32 land) {
    for (u32 k = 0; k < 65; k++) SINE[k] = (s16)(world_sine[k >> 1] >> 16 * (k & 1));
    for (u32 k = 0; k < MEMOS; k++) memos[k].i = -1;
    for (u32 k = 0; k < 16; k++) patch_at[k] = 0xFFFF;
    crest_of(v->seed, land);
    texture_of(v->seed, land);
    plain_of();
}

/* ------------------------------------------------------------------ a cell's columns, once a cell */

/* the px a cell's rows may ask for: its own, and 3 more either side for the lake's ripple */
#define SPAN (LANDSCAPE_CW + 2 * WORLD_RIPPLES)
#define EACH(list) for (s32 k = COUNT_OF(list) - 1; k >= 0; k--) /* the last on top: front to back */

static s32 win; /* the first of them */
static u8 behind[WORLD_MOST_BEHIND][SPAN], before[WORLD_MOST_BEFORE][SPAN];            /* the swells' lines */
static u8 behind_top[WORLD_MOST_BEHIND], before_top[WORLD_MOST_BEFORE], crest_top;     /* and the least row of each, and of the massif's */
static u8 trees[WORLD_MOST_FORESTS][WORLD_TREE_SLOTS];                                 /* the forests' heights, by slot */
static s16 trees_from[WORLD_MOST_FORESTS];                                             /* and the slot of the first */
static s16 curtain_line[WORLD_MOST_AURORA][SPAN], curtain_deep[WORLD_MOST_AURORA][SPAN];
static u8 slopes[WORLD_MOST_PEAKS][SPAN]; /* each peak's own top row */
static u8 level[SPAN];  /* the ground's moisture in its steps */
static s16 reach[SPAN]; /* how far the snow has come over its patches */

static u8 line_of(const struct landscape_view *v, const volatile s16 *s, u8 *out) { /* tiles.landscape.swell */
    const s32 layer = s[0], foot = s[1], high = s[2], p = s[3];
    s32 top = 255;
    memos[LINE_NOISE].i = -1;
    for (s32 i = 0; i < (s32)SPAN; i++) {
        const s32 y = foot - ((high * noise_memo(&memos[LINE_NOISE], v->seed, (u32)layer, win + i + OFF, (u32)p)) >> 8);
        out[i] = (u8)y, top = imin(top, y);
    }
    return (u8)top;
}

static u8 made; /* which of them hold: SCENERY, LAND, SLOPES */
enum { SCENERY = 1, LAND = 2, SLOPES = 4 };

static void scenery_window(const struct landscape_view *v) {
    made |= SCENERY;
    EACH(BEHIND) behind_top[k] = line_of(v, ART_LIST(BEHIND, k), behind[k]);
    EACH(BEFORE) before_top[k] = line_of(v, ART_LIST(BEFORE, k), before[k]);
    crest_top = 255;
    for (s32 x = imax(win, 0); x < imin(win + (s32)SPAN, W); x++)
        if (CREST[x] < crest_top) crest_top = CREST[x];
    EACH(FORESTS) {
        const volatile s16 *f = ART_LIST(FORESTS, k);
        trees_from[k] = (s16)held((win + OFF) / f[4] - 1);
        for (s32 j = 0; j < WS(TREE_SLOTS); j++)
            trees[k][j] = (u8)(f[2] + (((s32)(hash3(v->seed, (u32)f[0], (u32)(trees_from[k] + j)) >> 24) * f[3]) >> 8));
    }
    if (v->stars) EACH(AURORA) {
        const volatile s16 *a = ART_LIST(AURORA, k);
        const s32 top = a[0], phase = a[1], sway = a[2], deep = a[3];
        memos[LINE_NOISE].i = -1;
        for (s32 i = 0; i < (s32)SPAN; i++) {
            const s32 x = clampi(win + i, 0, W - 1);
            curtain_line[k][i] = (s16)(top + ((sway * sin256((u32)((x * 256) / 300 + phase)) + (sway >> 1) * sin256((u32)((x * 256) / 118 + 2 * phase))) >> 8));
            curtain_deep[k][i] = (s16)imax((deep >> 1) + ((noise_memo(&memos[LINE_NOISE], v->seed, WORLD_CURTAIN, x * 16 + phase * 64, 6) * deep) >> 8), 1);
        }
    }
}

static void land_window(const struct landscape_view *v) {
    made |= LAND;
    for (s32 i = 0; i < (s32)SPAN; i++) {
        const s32 x = clampi(win + i, 0, W - 1);
        level[i] = (u8)(eco_moist((u32)div6(x)) >> 22); /* of MOIST_STEP 256ths */
        if (!v->snow) continue;
        const s32 xc = imax(x - 3, 0), c0 = div6(xc), c1 = imin(c0 + 1, SV(NCOLS) - 1), a = v->deep[c0] << 4, b = v->deep[c1] << 4;
        reach[i] = (s16)(((a + (((b - a) * (xc - 6 * c0) * 171) >> 10)) * 5) >> 2);
    }
}

/* ------------------------------------------------------------------ the scenery */

/* n px of ink where nothing is yet; how many it wrote */
#define COVER(i, with) (out[i] = (u8)held((s32)(with)), left--)
#define OPEN(i) (out[i] == NONE)

static s32 forest_row(const volatile s16 *f, s32 k, s32 y, s32 xa, s32 xb, u8 *out, s32 left) { /* tiles.landscape.treeline */
    if (y >= f[5] || y < f[1] - f[2] - f[3]) return left;
    for (s32 j = 0; j < WS(TREE_SLOTS); j++) {
        const s32 slot = trees_from[k] + j, r = y - (f[1] - trees[k][j]);
        if (r < 0) continue;
        const s32 cx = slot * f[4] - OFF + (f[4] >> 1), wide = (((r * 11) >> 4) + ((r & 3) < 2)) >> 1;
        /* a tree is looked for in its own slot and the two beside it */
        const s32 a = imax(imax(cx - wide, (slot - 1) * f[4] - OFF), xa), b = imin(imin(cx + wide, (slot + 2) * f[4] - OFF - 1), xb);
        for (s32 x = a; x <= b; x++)
            if (OPEN(x - xa)) COVER(x - xa, f[6]);
    }
    return left;
}

static s32 swell_row(const u8 *line, s32 ink, s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    for (s32 x = xa; x <= xb; x++)
        if (y > line[x - win] && OPEN(x - xa)) COVER(x - xa, ink);
    return left;
}

static s32 massif_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out, s32 left, int mirror) {
    const s32 wander = ART(WANDER) ? ((noise(v->seed, WORLD_EDGE, y * 16, 6) - 128) * ART(WANDER)) >> 7 : 0;
    const s32 shear = ART(SHEAR), from = y - ART(HAZE), pales = art[WORLD_A_HAZE + 1], lost = art[WORLD_A_HAZE + 2];
    if (!(made & SLOPES) && !(mirror && back_plain)) {
        made |= SLOPES;
        for (s32 k = 0; k < peaks; k++) slope_of(v->seed, k, win, (s32)SPAN, slopes[k]);
    }
#define CAP(j) (art[WORLD_A_CAP + (j)] + (((art[WORLD_A_SNOWED + (j)] - art[WORLD_A_CAP + (j)]) * v->white) >> 3))
    const s32 deep = CAP(0), more = CAP(1), bare = CAP(2);
#undef CAP
    for (s32 x = xa; x <= xb; x++) {
        const s32 i = x - xa;
        if (y < CREST[x] || !OPEN(i)) continue;
        if (mirror && back_plain) {
            COVER(i, I(HAZE));
            continue;
        }
        const s32 hz = from + HAZED[x];
        if (hz >= lost) {
            COVER(i, I(HAZE));
            continue;
        }
        s32 whose = peaks - 1; /* the nearest that shows here (tiles.worlds.peaks) */
        while (whose && y < slopes[whose][x - win]) whose--;
        const s32 depth = y - slopes[whose][x - win], pk = peak_x[whose];
        const int lit = (v->sx < 240 ? x - pk : pk - 1 - x) < peak_lit[whose] + wander;
        const s32 lean = (depth * shear) >> 4, u = (x < pk ? x + lean : x - lean) + OFF, high = peak_high[whose];
        if (depth * 256 < high * (deep + more) &&
            depth * 256 < high * (deep + ((noise_memo(&memos[CAP_NOISE], v->seed, LANDSCAPE_L_SNOW, u * 16, 7) * more) >> 8)) &&
            noise_memo(&memos[CAP_NOISE + 1], v->seed, LANDSCAPE_L_SNOW2, u * 16, 6) > bare) {
            COVER(i, lit ? I(SNOW_LIT) : I(SNOW_DARK));
            continue;
        }
        s32 ink = -1;
        if (hz >= pales) ink = lit ? I(ROCK_LIT_H) : I(ROCK_DARK_H);
        else
            for (s32 k = COUNT_OF(MARKS) - 1; k >= 0 && ink < 0; k--) {
                const volatile s16 *m = ART_LIST(MARKS, k);
                const s32 its = m[lit ? 6 : 7];
                if (its < 0) continue;
                if (noise_memo(&memos[k], v->seed, (u32)m[0], imax(u * m[1] + depth * m[2] + y * m[3], 0), (u32)m[4]) > m[5] + depth * m[8]) ink = its;
            }
        COVER(i, ink >= 0 ? (u32)ink : lit ? I(ROCK_LIT) : I(ROCK_DARK));
    }
    return left;
}

/* the px of xa..xb within a puff's reach on this row, a bit each from xa: those whose distance across, squared, is under r2 */
static u32 puff_px(s32 r2, s32 rad, s32 at, s32 xa, s32 xb) {
    u32 px = 0;
    for (s32 x = imax(xa, at - rad); x <= imin(xb, at + rad); x++)
        if ((x - at) * (x - at) < r2) px |= 1u << (x - xa);
    return px;
}

static s32 cloud_row(const struct landscape_view *v, const struct world_cloud *e, s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    u32 in = 0;
    for (u32 j = 0; j < WORLD_PUFFS; j++) {
        const s32 at = e->rx[j], rad = e->rad[j];
        if (at - rad > xb || at + rad < xa) continue;
        const s32 dy = y - e->ry[j], r2 = rad * rad;
        if (dy * dy * 4 < r2) in |= puff_px(r2 - dy * dy * 4, rad, at, xa, xb);
    }
    if (!in) return left;
    const u32 ink = v->rain > ONE / 2 ? I(STORM_LIT) : I(CLOUD_LIT);
    for (s32 i = 0; in; i++, in >>= 1)
        if (in & 1 && OPEN(i)) COVER(i, ink);
    return left;
}

static s32 curtain_row(const struct landscape_view *v, s32 k, s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    const u32 ink = (u32)ART_LIST(AURORA, k)[4];
    const s32 off = (y - v->sy) * (y - v->sy); /* it hangs behind the moon and its halo */
    for (s32 x = xa; x <= xb; x++) {
        const s32 dy = y - curtain_line[k][x - win];
        /* thinner down: of the dither's 16 steps those from dy * 16 / deep on */
        if (dy > 0 && OPEN(x - xa) && off + (x - v->sx) * (x - v->sx) >= imax(v->glow2, v->sun2) && dy * 16 < (bayer4(x, y) + 1) * curtain_deep[k][x - win]) COVER(x - xa, ink);
    }
    return left;
}

static void heavens_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out) { /* tiles.landscape.heavens */
    const s32 dy = y - v->sy, dy2 = dy * dy;
    const int halo = dy2 < v->glow2, stars = v->stars && y < SV(STARS);
    const s32 band = imin(SV(SKY_BANDS) - 1, (y * SV(SKY_STEP)) >> 10), f = y - (band * 1024 + SV(SKY_STEP) - 1) / SV(SKY_STEP);
    const s32 next = band < SV(SKY_BANDS) - 1 && f >= SV(SKY_DITHER) ? (f - SV(SKY_DITHER) + 1) * 4 : 0;
    const u32 plain = I(SKY0) + (u32)band;
    if (!halo && !stars) { /* most of the sky: its band, the next showing through */
        u8 pair[4];
        for (s32 i = 0; i < 4; i++) pair[i] = (u8)(plain + (bayer4(xa + i, y) < next));
        for (s32 i = 0; i <= xb - xa; i++)
            if (OPEN(i)) out[i] = pair[i & 3];
        return;
    }
    for (s32 x = xa; x <= xb; x++) {
        u8 *to = &out[x - xa];
        if (*to != NONE) continue;
        if (halo) {
            const s32 dx = x - v->sx, d2 = dx * dx + dy2;
            if (d2 < v->glow2) {
                *to = (u8)(d2 < v->sun2 ? sun_ink(v, x, y) : d2 < v->glow1 ? I(GLOW1) : I(GLOW2));
                continue;
            }
        }
        if (stars) {
            const u32 hs = hash3(v->seed, LANDSCAPE_L_STAR, (u32)((y << 9) + x));
            if ((hs & 1023) < 5) {
                *to = hs >> 31 ? I(STAR_A) : I(STAR_B);
                continue;
            }
        }
        *to = (u8)(plain + (bayer4(x, y) < next));
    }
}

/* the scenery's parts on a row, from the nearest: the forests and the low land, the far land, the clouds, the aurora */
static s32 near_land_row(s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    EACH(FORESTS) left = forest_row(ART_LIST(FORESTS, k), k, y, xa, xb, out, left);
    EACH(BEFORE)
        if (y > before_top[k]) left = swell_row(before[k], ART_LIST(BEFORE, k)[4], y, xa, xb, out, left);
    return left;
}

static s32 far_land_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out, s32 left, int mirror) {
    if (left && y >= crest_top) left = massif_row(v, y, xa, xb, out, left, mirror);
    EACH(BEHIND)
        if (left && y > behind_top[k]) left = swell_row(behind[k], ART_LIST(BEHIND, k)[4], y, xa, xb, out, left);
    return left;
}

static s32 clouds_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    for (s32 k = WS(CLOUDS) - 1; k >= 0 && left; k--) {
        const struct world_cloud *e = &v->clouds[k];
        if (e->there && y >= e->top && y <= e->bottom && y < e->floor) left = cloud_row(v, e, y, xa, xb, out, left);
    }
    return left;
}

static s32 aurora_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out, s32 left) {
    if (v->stars) EACH(AURORA) left = curtain_row(v, k, y, xa, xb, out, left);
    return left;
}

/* what the lake reflects, on a row above it; mirror: as its water shows it, without the detail that is one ink there */
static void scenery_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out, int mirror) {
    s32 left = xb - xa + 1;
    if (y >= SV(WATER) - ART(SHORE)) {
        for (s32 i = 0; i < left; i++) out[i] = I(GRASS_FAR);
        return;
    }
    for (s32 i = 0; i < left; i++) out[i] = NONE;
    if (!(made & SCENERY)) scenery_window(v);
    left = near_land_row(y, xa, xb, out, left);
    left = far_land_row(v, y, xa, xb, out, left, mirror);
    left = clouds_row(v, y, xa, xb, out, left);
    left = aurora_row(v, y, xa, xb, out, left);
    if (left) heavens_row(v, y, xa, xb, out);
}

/* ------------------------------------------------------------------ the water and the ground */

static u32 mirrored_ink(u32 ink) { /* tiles.worlds.REFLECT */
    if (ink == I(SUN)) return I(WATER_SKY);
    return ink == WI(AURORA_LIT) || ink == WI(AURORA_DARK) ? WI(AURORA_DARK) : reflect(ink);
}

static void lake_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out) { /* tiles.worlds.lake_part */
    u8 above[SPAN];
    const s32 dy = y - SV(WATER), rp = ripple(v, dy, y), clock = (s32)lake_clock(v, y);
    const s32 lo = clampi(xa + rp, 0, W - 1), hi = clampi(xb + rp, 0, W - 1);
    scenery_row(v, mirrored(y), lo, hi, above, 1);
    const s32 light = v->up ? v->clear : 0, wide = (v->sr >> 1) + (dy >> 2), many = imax(WS(PATH_DASHES) - WS(PATH_FADES) * dy, 0) * light;
    s32 group = -1, dash = -1; /* the four px a streak or a dash takes, and what the last of each asked for was */
    int streak = 0, noise = 0;
    for (s32 x = xa; x <= xb; x++) {
        u8 *to = &out[x - xa];
        *to = (u8)mirrored_ink(above[clampi(x + rp, 0, W - 1) - lo]);
        if (y & 1) continue;
        const s32 off = iabs(x - v->sx + 2 * rp);
        if (!light || off >= wide + WS(PATH_CLEAR)) {
            if ((x + clock) >> 2 != group) {
                group = (x + clock) >> 2;
                streak = hash3(v->seed, LANDSCAPE_L_STREAK, (u32)((group << 9) + y)) >> 24 > 236;
            }
            if (streak) *to = I(WATER_STREAK);
        } else if (off < wide) {
            const s32 its = (x + 3 * (y >> 1)) >> 2;
            const s32 most = (many * clampi(GROUND_PX[x] - y, 0, 1 << WORLD_PATH_ENDS)) >> (3 + WORLD_PATH_ENDS);
            if (its != dash) dash = its, noise = (int)(hash3(v->seed, LANDSCAPE_L_STREAK + 1, (u32)((its << 9) + y + clock * 7)) >> 24);
            if (noise < (off * 2 < wide ? most : most >> 1)) *to = I(WATER_GLINT);
        }
    }
}

static s32 patch(const struct landscape_view *v, s32 i, s32 j) {
    const u32 key = (u32)((j << 8) + i), slot = (u32)((i & 3) | (j & 3) << 2);
    if (patch_at[slot] != key) patch_at[slot] = (u16)key, patch_is[slot] = (u8)(hash3(v->seed, WORLD_PATCH, key) >> 24);
    return patch_is[slot];
}

/* the ground and its snow (tiles.worlds.turf_part, snow_part), where it lies on this row */
static void ground_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out) {
    if (!(made & LAND)) land_window(v);
    const u32 row = LANDSCAPE_TEX_W * (u32)tex_y(y);
    s32 tx = tex_x(xa), held = -1, a = 0, a1 = 0, b = 0, b1 = 0;
    for (s32 x = xa; x <= xb; x++, tx = tx + 1 == SV(TEX_W) ? 0 : tx + 1) {
        const s32 d = y - GROUND_PX[x], come = v->snow ? reach[x - win] : 0;
        if (d < 0) continue;
        u8 *to = &out[x - xa];
        if (come > 0) {
            const s32 i = x >> 5, j = y >> 4, f = x & 31;
            if (i != held) held = i, a = patch(v, i, j), a1 = patch(v, i + 1, j), b = patch(v, i, j + 1), b1 = patch(v, i + 1, j + 1);
            const s32 over = a + (((a1 - a) * f) >> 5), under = b + (((b1 - b) * f) >> 5), grain = GRAIN[row + (u32)tx];
            const s32 bare = (((over + (((under - over) * (y & 15)) >> 4)) * 7) >> 3) + (grain >> 4);
            if (bare < come) {
                *to = bare >= come - 8 || (grain > WS(SPECKS) && d > 3) ? I(SNOW_DARK) : I(SNOW_LIT);
                continue;
            }
        }
        const u32 turf = TURF[row + (u32)tx];
        *to = (u8)(d < 2 ? I(GRASS_LIT) : d <= 4 || !(turf & 3) ? I(GRASS) : turf & 2 ? I(GRASS_DARK) : level[x - win] < turf >> 2 ? I(DRY) : I(GRASS_LIT));
    }
}

static void back_row(const struct landscape_view *v, s32 y, s32 xa, s32 xb, u8 *out) {
    s32 a = xa, b = xb; /* what lies over the ground */
    while (a <= b && y >= GROUND_PX[a]) a++;
    while (b >= a && y >= GROUND_PX[b]) b--;
    if (a <= b) {
        if (y >= SV(WATER)) lake_row(v, y, a, b, out + (a - xa));
        else scenery_row(v, y, a, b, out + (a - xa), 0);
    }
    if (a > xa || b < xb || a > b) ground_row(v, y, xa, xb, out);
    else
        for (s32 x = a; x <= b; x++)
            if (y >= GROUND_PX[x]) { /* a rise of the ground within the row */
                ground_row(v, y, xa, xb, out);
                break;
            }
}

/* the land and all behind it, where what stands in front leaves a pixel of the cell */
void back_cell(const struct landscape_view *v, struct world_cell *at) {
    u8 row[LANDSCAPE_CW], *ink = at->ink;
    const s32 x0 = at->x0, y0 = at->y0;
    win = x0 - WS(RIPPLES), made = 0;
    for (s32 y = y0; y < y0 + SV(CH); y++, ink += SV(CW)) {
        s32 a = 0, b = SV(CW) - 1;
        while (a <= b && ink[a] != NONE) a++;
        while (b >= a && ink[b] != NONE) b--;
        if (a > b) continue;
        back_row(v, y, x0 + a, x0 + b, row);
        for (s32 i = a; i <= b; i++)
            if (ink[i] == NONE) ink[i] = row[i - a];
    }
}
