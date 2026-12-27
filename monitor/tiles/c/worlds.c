/* The model's worlds on the OSD: picture.h for all of them, from the rows of tiles.chip.tables (tiles.worlds, tiles.light and
   tiles.canvas are the rule; tests/test_chip_worlds.py holds every pixel, colour and cell equal).

   A frame: its view (picture_moment: the sun, what moves; and once a step what the state gives, where plants stand, how deep the snow
   lies, the clouds), its palette, then its cells. A cell is drawn again only when what its inks are made of has changed. That
   is a signature a cell, made a row of cells at a time: first what the background there reads, then everything that stands or
   moves adds itself to the cells its box meets (row_signatures), so 600 cells that need nothing cost little. */
#include "display.h"
#include "worlds.h"

#define MEMOS 0
#include "landscape_arith.h"
#include "landscape_ground.h"
#include "landscape_water.h"

/* what the display keeps between frames: each cell's code (0xFFFF: none), the signature of what it was drawn from, the free
   codes */
#define LANDSCAPE_PRIVATE (LANDSCAPE_NCODES - LANDSCAPE_PER)
struct landscape_display {
    u32 hash[LANDSCAPE_CELLS];
    u16 code[LANDSCAPE_CELLS];
    u32 free[(LANDSCAPE_PRIVATE + 31) / 32];
    u32 light_key, flicker; /* what the palette was last drawn from */
    u8 still, lit; /* the view's still part and the palette hold */
    u32 salt;               /* mixed into every signature: a new one draws every cell again */
};

static struct landscape_view view;
static struct landscape_display display;
static u16 run_first[LANDSCAPE_NRUNS], run_count[LANDSCAPE_NRUNS]; /* the canvas's codes (code_of) */
#define PICK ((u8 *)GRAM(ECO_PICK_AT)) /* the palette group each cell shows */

/* the groups made for the moment (tiles.live), after the fitted ones in the palette: their inks, what each was made for (0: it is
   free), and those being cleared, a bit each */
#define MADE ((u8(*)[LANDSCAPE_PER])GRAM(ECO_MADE_AT))
static u32 gain[WORLD_LIVE], clearing;

/* ------------------------------------------------------------------ a world, once */

/* over a cell's columns: the ground line's least and most row, the massif's */
static u8 ground_top[LANDSCAPE_COLS], ground_low[LANDSCAPE_COLS], crest_top[LANDSCAPE_COLS], crest_low[LANDSCAPE_COLS];

static void extent(const u8 *line, u8 *top, u8 *low) {
    for (u32 c = 0; c < LANDSCAPE_COLS; c++) {
        top[c] = 255, low[c] = 0;
        for (u32 x = LANDSCAPE_CW * c; x < LANDSCAPE_CW * (c + 1); x++) {
            if (line[x] < top[c]) top[c] = line[x];
            if (line[x] > low[c]) low[c] = line[x];
        }
    }
}

u32 picture_there(void) { return 1; }

void picture_land(u32 land, u32 seed) {
    struct landscape_view *v = &view;
    v->land = land < WORLD_COUNT ? land : 0; /* a biome with no row here is drawn as the first */
    v->seed = seed & 0xFFFF;
    for (u32 k = 0; k < WORLD_HOT; k++) art[k] = (s16)art_cold(v->land, k);
    for (u32 r = 0; r < LANDSCAPE_NRUNS; r++) run_first[r] = landscape_run_first[r], run_count[r] = landscape_run_count[r];
    for (u32 c = 0; c < LANDSCAPE_NCOLS; c++) v->ground[c] = (s16)((WHOLE(GROUND(c)) >> WORLD_STATE_PX) - SV(MEADOW));
    for (s32 x = 0; x < W; x++) GROUND_PX[x] = (u8)clampi(ground_line(v, x), 0, 255);
    back_land(v, v->land);
    front_land(v);
    extent(GROUND_PX, ground_top, ground_low);
    extent(CREST, crest_top, crest_low);
    display.still = 0;
}

/* ------------------------------------------------------------------ a frame's view */

/* The sun by day, the moon by night, and the daylight, from the day's sine and cosine at 2**14 from midnight
   (tiles.landscape.sun, daylight). */
static void sun_begin(struct landscape_view *v, s32 s, s32 c) {
    s32 up = -c;
    if (up > -1311) {
        v->sx = 240 - ((202 * s) >> 14), v->sy = SV(HORIZON) - ((SV(SUN_ARC) * up) >> 14), v->sr = 16, v->moon = 0, v->up = up > 0;
    } else {
        v->sx = 240 + ((202 * s) >> 14), v->sy = SV(HORIZON) + ((SV(SUN_ARC) * up) >> 14), v->sr = 12, v->moon = 1, v->up = 1;
    }
    s32 r = v->sr;
    v->sun2 = r * r, v->moon2 = (r * r * 9) / 10;
    v->light = clampi(8192 - ((6 * c * 6554) >> 16), 0, 1 << 14);
    v->stars = v->light < 4000;
}

static s32 pose_rows(u32 pose) { return (s32)(world_poses[pose] >> 12 & 31); }
static s32 pose_wide(u32 pose) { return (s32)(world_poses[pose] >> 17); }

/* how: its inks (world_sprite_inks), and over them (<< 8) whether it faces left */
static void show_sprite(struct landscape_view *v, u32 pose, u32 lane, s32 x0, s32 y0, u32 how) {
    if (v->nsprites == LANDSCAPE_SPRITES || x0 >= W || x0 <= -32) return;
    const u32 p = world_poses[pose];
    struct landscape_sprite *e = &v->sprites[v->nsprites++];
    e->x0 = (s16)held(x0), e->y0 = (s16)held(y0), e->first = (u16)(p & 0xFFF), e->rows = (u8)(p >> 12 & 31), e->wide = (u8)(p >> 17);
    e->lane = (u8)held((s32)lane), e->flip = how >> 8 != 0, e->inks = (u8)held((s32)how);
}

/* The seeds a press sends down the wind, each to where its plant will stand (tiles.landscape.seeds). */
static void seeds_of(struct landscape_view *v) {
    s32 side = v->wind >= 0 ? -1 : 1;
    for (s32 c = 0; v->sprouted && c < SV(NCOLS); c++) {
        if (v->sprouted[c] == LANDSCAPE_LANDED) continue;
        s32 u = flight(v, (u32)c), lane, base;
        if (u < 0 || u >= 256 || (base = plant_base(v, c, &lane)) < 0) continue;
        s32 to_go = 256 - u, far = (to_go * to_go) >> 8;
        s32 sway = (SIN256((u * 3 + c * 40) & 255) * 5 * to_go) >> 16;
        show_sprite(v, WORLD_POSE_SEED, LANDSCAPE_LANE_AIR, 6 * c - 3 + side * ((SV(SEED_FAR) * far) >> 8),
                   base - 10 - ((SV(SEED_HIGH) * far) >> 8) + sway, WORLD_SEED_INKS);
    }
}

/* an animal with its feet at px, `depth` in front of the ground line and lift px up (tiles.worlds.standing) */
static void standing(struct landscape_view *v, u32 pose, s32 px, s32 depth, s32 lift, u32 how) {
    const s32 wide = pose_wide(pose), base = GROUND_PX[clampi(px, 0, W - 1)] + depth;
    u32 lane = 0;
    while (lane + 1 < LANDSCAPE_NLANES && depth >= landscape_lanes[lane + 1]) lane++;
    show_sprite(v, pose, lane, px - (how >> 8 ? wide - 1 - (wide >> 1) : wide >> 1), base + 1 - pose_rows(pose) - lift, how);
}

/* what moves, the last on top within its lane (tiles.worlds.sprites) */
static void sprites_of(struct landscape_view *v) {
    v->nsprites = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        const struct walker *w = &WALKERS[k];
        const u32 act = WALKER_ACT(w), left = WALKER_LEFT(w);
        if (act == GAIT_GONE) continue;
        const s32 px = gait_px(w, v->phase);
        if (act == GAIT_PUFF) { /* it goes up, hangs, and settles */
            const u32 count = WALKER_COUNT(w);
            const int small = (count == GAIT_PUFFS && v->phase < 96) || count == 1;
            standing(v, small ? WORLD_POSE_PUFF_SMALL : WORLD_POSE_PUFF_BIG, px, w->depth, 0, WORLD_PUFF_INKS);
            continue;
        }
        struct eco_creature c;
        eco_creature(k, &c);
        const u32 skin = skin_of(c.who);
        if (c.who != WORLD_FLYER) {
            const u32 f = gait_frame(k, w, skin, v->phase, v->t);
            standing(v, f & 0xFF, px, w->depth, (s32)(f >> 8), left << 8 | skin);
            continue;
        }
        const s32 py = 40 + ((14 * sin256((u32)(((px + OFF) * 256) / 280))) >> 8);
        for (u32 j = 0; j < LANDSCAPE_FLOCK; j++) {
            const s32 dx = landscape_flock[2 * j];
            show_sprite(v, gait_wings(k + 3 * j, w, skin, v->phase) & 0xFF, LANDSCAPE_LANE_BIRDS, px - 7 + (left ? -dx : dx), py + landscape_flock[2 * j + 1], left << 8 | skin);
        }
    }
    seeds_of(v);
}

static void plants_of(struct landscape_view *v) {
    v->nplants = 0;
    for (s32 c = 0; c < SV(NCOLS); c++) {
        s32 lane, base = plant_base(v, c, &lane);
        if (base < 0 || flight(v, (u32)c) < 256) continue; /* none, or its seed is still in the air */
        const u32 kind = eco_kind((u32)c);
        const s32 growth = COLUMN(c, GROWTH), g12 = imax(0, growth) >> 12;
        const int wilts = COLUMN(c, HEALTH) < WS(WILTS);
        u32 look = (kind - 1) | (u32)lane << LOOK_LANE;
        struct world_plant *p = &PLANTS[v->nplants++];
        s32 h, reach = 7;
        if (wilts) look |= LOOK_WILTS;
        if (kind == LANDSCAPE_GRASS) h = 4 + ((g12 * 12) >> 12);
        else if (kind == LANDSCAPE_FLOWER) {
            h = 5 + ((g12 * 12) >> 12);
            if (growth > (ONE * 9) / 20 && !wilts) look |= LOOK_GROWN;
            if (hash3(v->seed, WORLD_TWIG, (u32)c) >> 31) look |= LOOK_OTHER;
        } else {
            const volatile s16 *shape = kind == LANDSCAPE_TREE ? &ART(TREE) : &ART(SHRUB);
            const s32 r = (s32)(hash3(v->seed, WORLD_PLACE, 64 + (u32)c) >> 24);
            h = shape[2] + ((g12 * shape[3]) >> 12);
            h -= (h * r) >> 10; /* no two as high */
            if (growth > (ONE * 7) / 10 && !wilts) look |= LOOK_GROWN;
            if (r & 1) look |= LOOK_OTHER;
            if (snowy(c)) look |= LOOK_SNOWY;
            reach = ((shape[4] * h) >> 8) + 3;
        }
        p->c = (u8)held(c), p->base = (s16)held(base), p->h = (u8)held(h), p->look = (u8)held((s32)look), p->reach = (u8)held(reach);
    }
}

/* each column's snow, the mean of those about it, in 16ths; and how much of the ground is white (tiles.worlds.drift, View.white) */
static void snow_of(struct landscape_view *v) {
#define SNOW_AT(c) (WHOLE(COLUMN(clampi(c, 0, SV(NCOLS) - 1), SNOW)) >> 16)
    s32 sum = 0, all = 0;
    for (s32 c = -WS(DRIFT) - 1; c < WS(DRIFT); c++) sum += SNOW_AT(c);
    v->snow = 0;
    for (s32 c = 0; c < SV(NCOLS); c++) {
        sum += SNOW_AT(c + WS(DRIFT)) - SNOW_AT(c - WS(DRIFT) - 1);
        all += SNOW_AT(c);
        v->deep[c] = (u8)(sum / ((2 * WS(DRIFT) + 1) * 16));
        v->snow |= v->deep[c];
    }
    v->white = (u8)((all / SV(NCOLS) + 16) >> 5);
#undef SNOW_AT
}

static void clouds_of(struct landscape_view *v) { /* tiles.worlds.cloud */
    for (s32 k = 0; k < WS(CLOUDS); k++) {
        struct world_cloud *e = &v->clouds[k];
        const s32 s = imin(44, imax(0, (((v->rain >> 16) - 44 * k + 24) * 5) >> 3));
        e->there = s >= 5;
        if (!e->there) continue;
        const u32 h = hash3(v->seed, WORLD_DRIFTS, (u32)k), span = LANDSCAPE_W + 160;
        const s32 cx = (s32)(((h & 1023) + ((v->t * (2 + ((u32)k & 1))) >> 3) + (u32)k * 131) % span) - 80;
        const s32 cy = 26 + (s32)(((h >> 24) * 26) >> 8) + 8 * (k & 1);
        e->floor = (s16)(cy + ((s * WS(FLOOR)) >> 4));
        e->left = 32767, e->right = -32768, e->top = 32767, e->bottom = -32768;
        for (u32 j = 0; j < WORLD_PUFFS; j++) {
            const u32 p = world_puffs[j];
            const s32 ox = (s32)(p << 22) >> 22, oy = (s32)(p << 12) >> 22, rr = (s32)(p >> 20);
            const s32 rx = cx + ((ox * s) >> 4), ry = cy + ((oy * s) >> 4), rad = imax(2, (rr * s) >> 4);
            e->rx[j] = (s16)rx, e->ry[j] = (s16)ry, e->rad[j] = (u8)rad;
            e->left = (s16)imin(e->left, rx - rad), e->right = (s16)imax(e->right, rx + rad);
            e->top = (s16)imin(e->top, ry - (rad >> 1)), e->bottom = (s16)imax(e->bottom, ry + (rad >> 1));
        }
        e->bottom = (s16)imin(e->bottom, e->floor - 1);
    }
}

/* How far the halo reaches (tiles.worlds.View.halo): never over a cloud, whose nearest puff's box ends it */
static void halo_of(struct landscape_view *v) {
    const s32 r2 = v->sr * v->sr;
    s32 reach = 100 + (((WS(HALO) - 100) * v->clear) >> 3);
    for (u32 k = 0; k < WORLD_CLOUDS; k++) {
        const struct world_cloud *e = &v->clouds[k];
        s32 least = WS(FAR_OFF);
        for (u32 j = 0; e->there && j < WORLD_PUFFS; j++) {
            const s32 up = e->rad[j] >> 1, dx = imax(iabs(v->sx - e->rx[j]) - e->rad[j], 0);
            const s32 dy = imax(imax(e->ry[j] - up - v->sy, v->sy - imin(e->ry[j] + up, e->floor - 1)), 0);
            least = imin(least, dx * dx + dy * dy);
        }
        reach = imin(reach, (least * 100) / r2);
    }
    reach = imax(reach, 100);
    v->glow1 = (s16)((r2 * imin(reach, SV(HALO_IN))) / 100), v->glow2 = (s16)((r2 * reach) / 100);
}

/* ------------------------------------------------------------------ what a cell's inks are made of */

#define SEED_HASH 0x811C9DC5u
static s32 both(s32 a, u32 bits, s32 b) { return (s32)((u32)a << bits | ((u32)b & ((1u << bits) - 1))); } /* b in the low bits */
static u32 still_key, sun_key; /* the step's state and the sprouts; the sun and what light it gives */
static u32 land_key[LANDSCAPE_COLS];          /* by cell column: the ground's moisture and snow */

/* The state as the picture reads it, and which sprouts have landed: while this holds nothing but sprites and colours moves. */
static u32 state_key(const struct landscape_view *v, u32 t) {
    u32 h = mix(SEED_HASH, (s32)t);
    for (u32 k = 0; k < ECO_GLOBALS; k++) h = mix(h, GLOB(k));
    for (u32 c = 0; c < ECO_COLS; c++) {
        h = mix(mix(mix(mix(h, COLUMN(c, MOIST_KIND)), COLUMN(c, GROWTH)), COLUMN(c, HEALTH)), COLUMN(c, SNOW));
        if (v->sprouted[c] != LANDSCAPE_LANDED) h = mix(h, (s32)(c << 1 | (flight(v, c) < 256)));
    }
    return h;
}

static void keys_of(const struct landscape_view *v) {
    sun_key = mix(mix(SEED_HASH, both(v->sx, 9, v->sy)), v->sr << 5 | v->clear << 1 | v->up);
    for (s32 c = 0; c < SV(COLS); c++) {
        u32 h = 0;
        for (s32 j = 2 * c; j < 2 * c + 2; j++) h = h << 3 | (u32)eco_moist((u32)j) >> 22;
        for (s32 j = 2 * c - 1; j < 2 * c + 3; j++) h = h << 5 | v->deep[clampi(j, 0, SV(NCOLS) - 1)];
        land_key[c] = h;
    }
}

void picture_moment(const struct picture_moment *m) {
    struct landscape_view *v = &view;
    v->t = m->t, v->frame = m->flicker, v->phase = m->phase, v->sprouted = m->sprouted;
    const u32 key = state_key(v, m->t);
    if (!display.still || key != still_key) { /* a step has been done, or another world begun */
        still_key = key;
        const s32 fair = ART(CLEAR);
        const u32 day = eco_turn(ECO_DAY);
        v->rain = (imax(0, GLOB(RAIN) - (fair << 16)) >> 8) * ((256 << 8) / (256 - fair));
        v->wind = GLOB(WIND) >> 1, v->warmth = GLOB(WARMTH), v->year = eco_turn(ECO_YEAR);
        sun_begin(v, eco_sine(day), eco_sine(day + 16384));
        v->clear = (u8)(8 - imin(8, (v->rain + (1 << 20)) >> 21));
        v->water = (s16)((WHOLE(GLOB(WATER)) >> WORLD_STATE_PX) - SV(MEADOW)); /* where plants may stand */
        const s32 falls = v->rain - (ONE * 9) / 20;
        v->density = (s16)(falls > 0 ? ((falls >> 16) * 120) / 141 : 0);
        v->lean = (s16)((v->wind >> 21) + (sin256(v->t * 5 & 255) >> 7));
        snow_of(v);
        clouds_of(v);
        halo_of(v);
        plants_of(v);
        keys_of(v);
    }
    sprites_of(v);
}

_Static_assert(LANDSCAPE_COLS % LANDSCAPE_SLICE == 0, "a slice of cells is of one row");
static u32 row_hash[LANDSCAPE_COLS]; /* the signatures of one row of cells */
static u32 row_made;              /* and which, plus one */

static void add(s32 x0, s32 x1, u32 h) {
    if (x1 < 0 || x0 >= W) return;
    const s32 b = imin(x1, W - 1) / SV(CW);
    for (s32 c = imax(x0, 0) / SV(CW); c <= b; c++) row_hash[c] = mix(row_hash[c], (s32)h);
}

/* Equal signatures: equal inks. A cell of the scenery reads the light on the massif and its snow, the night, the sun where its halo
   reaches; the lake its clock, the sun where its path lies, and the night and its clouds where they show in it; the ground its columns'
   moisture and snow; the near grass the wind; a wet cell its streaks' place. */
static __attribute__((noinline)) void row_signatures(const struct landscape_view *v, u32 row, u32 salt) {
    const s32 y0 = SV(CH) * (s32)row, y1 = y0 + SV(CH) - 1, halo = (v->sr * 9) / 4 + 1; /* under 2.2 radii */
    const s32 clock = (s32)lake_clock(v, y0), side = v->sx < 240;
    const int sunny = y1 >= v->sy - halo && y0 <= v->sy + halo, glows = v->stars && COUNT_OF(AURORA);
    const u32 fresh = mix(SEED_HASH, (s32)salt);
    row_made = row + 1;
    for (s32 c = 0; c < SV(COLS); c++) {
        const s32 x0 = SV(CW) * c, x1 = x0 + SV(CW) - 1, top = ground_top[c], low = ground_low[c];
        u32 h = fresh;
        if (y0 < SV(WATER) && y0 < low) {
            if (crest_top[c] <= y1) h = mix(h, side << 8 | v->white);
            if (crest_low[c] > y0) {
                h = mix(h, v->stars);
                if (sunny && x1 >= v->sx - halo && x0 <= v->sx + halo) h = mix(mix(h, both(v->sx, 9, v->sy)), both(v->sr, 9, v->glow2)); /* under 2**9: r2 * WORLD_HALO / 100 */
            }
        }
        if (y1 >= SV(WATER) && low > imax(y0, SV(WATER))) {
            h = mix(h, clock << 1 | v->stars);
            if (!back_plain) h = mix(h, side << 8 | v->white);
            if (x1 >= v->sx - WS(PATH_REACH) && x0 <= v->sx + WS(PATH_REACH)) h = mix(h, (s32)sun_key);
        }
        if (top <= y1) h = mix(h, (s32)land_key[c]);
        if (y1 >= H - SV(NEAR_ROWS)) h = mix(h, both(v->lean, 1, v->white >= WORLD_WHITE));
        if (v->density) {
            u32 across, down;
            if (falls_here(v, row * LANDSCAPE_COLS + (u32)c, &across, &down)) h = mix(h, (s32)(1u << 16 | (v->warmth >= WS(FROST)) << 17 | across << 8 | down));
        }
        row_hash[c] = h;
    }
    for (u32 k = 0; k < WORLD_CLOUDS; k++) {
        const struct world_cloud *e = &v->clouds[k];
        if (!e->there || e->top > y1 || e->bottom < y0) continue;
        const u32 h = mix(mix(mix(SEED_HASH, e->rx[1]), e->floor), e->rad[1] << 1 | (v->rain > ONE / 2));
        for (s32 c = imax(e->left, 0) / SV(CW); c < SV(COLS) && SV(CW) * c <= e->right; c++)
            if (crest_low[c] > y0) row_hash[c] = mix(row_hash[c], (s32)h);
    }
    /* on the lake a cloud is as the sky, but where it hides the aurora */
    const s32 far = mirrored(y1), near = mirrored(imax(y0, SV(WATER)));
    for (u32 k = 0; k < WORLD_CLOUDS && glows && y1 >= SV(WATER); k++) {
        const struct world_cloud *e = &v->clouds[k];
        if (!e->there || e->top > near || e->bottom < far) continue;
        const u32 h = mix(mix(mix(SEED_HASH, e->rx[1]), e->floor), e->rad[1]);
        for (s32 c = imax(e->left - WS(RIPPLES), 0) / SV(CW); c < SV(COLS) && SV(CW) * c <= e->right + WS(RIPPLES); c++)
            if (ground_low[c] > imax(y0, SV(WATER))) row_hash[c] = mix(row_hash[c], (s32)h);
    }
    for (u32 k = 0; k < WORLD_MOST_FRAME; k++) {
        const struct world_box *b = &framing[k];
        if (b->y0 > y1 || b->y1 < y0 || b->x0 > b->x1) continue;
        const s32 cx = ART_LIST(FRAME, k)[7];
        add(b->x0, b->x1, mix(k + 1, (v->sx < cx) << 1 | snowy(imin(SV(NCOLS) - 1, div6(cx)))));
    }
    for (u32 k = 0; k < v->nplants; k++) {
        const struct world_plant *p = &PLANTS[k];
        if (p->base + plant_sink(p) < y0 || p->base - plant_rise(p) > y1) continue;
        const s32 x = 6 * p->c + 3;
        add(x - p->reach, x + p->reach, mix(mix(SEED_HASH ^ p->c, both(p->base, 1, v->sx < x)), p->h << 8 | p->look));
    }
    for (u32 k = 0; k < v->nsprites; k++) {
        const struct landscape_sprite *e = &v->sprites[k];
        if (e->y0 > y1 || e->y0 + e->rows <= y0) continue;
        add(e->x0, e->x0 + e->wide - 1, mix(mix(mix(SEED_HASH, e->x0), e->y0), e->first | e->inks << 16 | e->flip << 24 | e->lane << 25));
    }
}

/* ------------------------------------------------------------------ the palette */

/* ink j's colours by light in this season (tiles.worlds.keys), 12 bytes as tiles.light has them; the last one asked for kept */
static const u8 *keys_at(const struct landscape_view *v, u32 j) {
    static u8 of[12];
    static u32 which; /* an ink, plus one */
    static u32 when;  /* the season, and the world */
    const u32 now = v->land << 16 | v->year;
    if (which == j + 1 && when == now) return of;
    which = j + 1, when = now;
    const volatile u32 *c = &world_colours[4 * (WORLD_NINKS * v->land + j)], kind = c[0] >> 24;
    if (kind == WORLD_OWN) {
        for (u32 light = 0; light < 4; light++) {
            const u32 rgb = c[light];
            for (u32 ch = 0; ch < 3; ch++) of[3 * light + ch] = (u8)(rgb >> 8 * ch);
        }
        return of;
    }
    const u32 q = v->year >> 14 & 3, from = c[q], to = c[(q + 1) & 3];
    const s32 part = clampi(((s32)(v->year & 16383) - 4096) >> 5, 0, 256);
    s32 noon[3];
    for (u32 ch = 0; ch < 3; ch++) {
        const s32 a = from >> 8 * ch & 0xFF, b = to >> 8 * ch & 0xFF;
        noon[ch] = a + (((b - a) * part) >> 8);
    }
    for (u32 light = 0; light < 4; light++) {
        const u32 times = world_tint[8 * kind + 2 * light], plus = world_tint[8 * kind + 2 * light + 1];
        for (u32 ch = 0; ch < 3; ch++)
            of[3 * light + ch] = (u8)imin(((noon[ch] * (s32)(times >> 10 * ch & 1023)) >> 8) + (s32)(plus >> 10 * ch & 1023), 255);
    }
    return of;
}

static void world_colours_of(const struct landscape_view *v, u8 out[WORLD_NINKS][3]);

/* the ink of palette entry e: of a fitted group, or of one made for the moment */
static u32 ink_of_entry(const struct landscape_view *v, u32 e) {
    if (e < WORLD_FIXED * LANDSCAPE_PER) return world_inks[WORLD_FIXED * v->land + (e >> 2)] >> 8 * (e & 3) & 0xFF;
    return MADE[(e >> 2) - WORLD_FIXED][e & 3];
}

/* whether the flicker moves ink i's colour */
static int flickers(u32 i) {
    return i == I(STAR_A) || i == I(STAR_B) || i == I(WATER_STREAK) || i == I(WATER_GLINT) || i == WI(AURORA_LIT) || i == WI(AURORA_DARK);
}

/* every ink's colour at a moment (tiles.light.colours) */
void landscape_colours(const struct landscape_view *v, u8 out[WORLD_NINKS][3]) {
    s32 li = v->light, one = 1 << LANDSCAPE_LQ, rain = v->rain;
    s32 tw = (imax(0, one - 3 * iabs(li - (one >> 1))) * 14) >> 4;
    s32 r = rain > (ONE >> 2) ? imin(one, imax(0, ((rain - (ONE >> 2)) >> (LANDSCAPE_Q - LANDSCAPE_LQ)) * 16 / 7)) : 0;
    for (u32 i = 0; i < WORLD_NINKS; i++) {
        u32 j = i;
        if ((v->frame >> 2) & 1) j = i == I(STAR_A) ? I(STAR_B) : i == I(STAR_B) ? I(STAR_A) : i;
        for (u32 ch = 0; ch < 3; ch++) {
            const u8 *k = keys_at(v, j) + ch;
            s32 night = k[0], twi = k[3], day = k[6], wet = k[9];
            s32 clear = night + (((day - night) * li) >> LANDSCAPE_LQ);
            clear += ((twi - clear) * tw) >> LANDSCAPE_LQ;
            s32 grey = wet + (((day - wet) * 7373) >> LANDSCAPE_LQ), over = wet + (((grey - wet) * li) >> LANDSCAPE_LQ);
            out[i][ch] = (u8)clampi(clear + (((over - clear) * r) >> LANDSCAPE_LQ), 0, 255);
        }
    }
    static const u8 shimmer[4] = {0, 1, 2, 1}; /* tiles.light.SHIMMER, eighths */
    s32 s = shimmer[v->frame & 3];
    for (u32 ch = 0; ch < 3; ch++) {
        s32 streak = out[I(WATER_STREAK)][ch], glint = out[I(WATER_GLINT)][ch];
        out[I(WATER_STREAK)][ch] = (u8)clampi(streak + (((glint - streak) * s) >> 3), 0, 255);
        out[I(WATER_GLINT)][ch] = (u8)clampi(glint - (((glint - streak) * s) >> 3), 0, 255);
    }
}

/* The palette: every entry when the light, the rain or the display is new, else those of the inks that flicker. */
void landscape_palette(const struct landscape_view *v, struct landscape_display *d) {
    u32 key = mix(mix(mix(mix(0, v->light), v->rain), (s32)v->year), (s32)d->salt), all = !d->lit || key != d->light_key;
    if (!all && v->frame == d->flicker) return;
    d->light_key = key, d->flicker = v->frame, d->lit = 1;
    u8(*c)[3] = (u8(*)[3])GRAM(ECO_COLOURS_AT); /* kept: a group may be made while the cells are drawn */
    world_colours_of(v, c);
    for (u32 e = 0; e < LANDSCAPE_GROUPS * LANDSCAPE_PER; e++) {
        u32 i = ink_of_entry(v, e);
        if (!all && !flickers(i)) continue;
        canvas_palette(e, c[i][0], c[i][1], c[i][2]);
    }
}

/* the frame's colours; the aurora's two lean to each other and back (tiles.worlds.colours) */
static void world_colours_of(const struct landscape_view *v, u8 out[WORLD_NINKS][3]) {
    landscape_colours(v, out);
    const s32 whole_way = 1 << WORLD_SWAYS, k = (s32)(v->frame & ((1u << WORLD_SWAYS) - 1)), lean = imin(k, whole_way - k) << (8 - WORLD_SWAYS);
    for (u32 ch = 0; ch < 3; ch++) {
        const s32 a = out[WI(AURORA_LIT)][ch], b = out[WI(AURORA_DARK)][ch];
        out[WI(AURORA_LIT)][ch] = (u8)(a + (((b - a) * lean) >> 8));
        out[WI(AURORA_DARK)][ch] = (u8)(b + (((a - b) * lean) >> 8));
    }
}

/* ------------------------------------------------------------------ the cells */

/* The canvas's codes (tiles.chip.header.Display.codes) as runs of even codes: code_of(i) is the i-th, the PER solids first;
   index_of is its inverse. */
static u32 code_of(u32 i) {
    u32 r = 0;
    while (i >= run_count[r]) i -= run_count[r++];
    return run_first[r] + 2 * i;
}

static u32 index_of(u32 code) {
    u32 i = 0, r = 0;
    while (code - run_first[r] >= 2u * run_count[r]) i += run_count[r++];
    return i + (code - run_first[r]) / 2;
}

void landscape_reset(struct landscape_display *d) {
    for (u32 c = 0; c < LANDSCAPE_CELLS; c++) d->code[c] = 0xFFFF, d->hash[c] = 0;
    d->still = d->lit = 0;
    for (u32 c = 0; c < LANDSCAPE_CELLS; c++) PICK[c] = 0;
    for (u32 k = 0; k < WORLD_LIVE * LANDSCAPE_PER; k++) MADE[k / LANDSCAPE_PER][k % LANDSCAPE_PER] = 0;
    for (u32 k = 0; k < WORLD_LIVE; k++) gain[k] = 0;
    clearing = 0;
    for (u32 w = 0; w < (LANDSCAPE_PRIVATE + 31) / 32; w++) d->free[w] = 0;
    for (u32 i = 0; i < LANDSCAPE_PRIVATE; i++) d->free[i >> 5] |= 1u << (i & 31);
}

void landscape_setup(void) {
    u8 g[LANDSCAPE_GLYPH_BYTES];
    for (u32 v = 0; v < LANDSCAPE_PER; v++) {
        u8 b = (u8)(v * 0x55);
        for (u32 i = 0; i < LANDSCAPE_GLYPH_BYTES; i++) g[i] = b;
        canvas_glyph(code_of(v), g);
    }
}

void landscape_forget(struct landscape_display *d) { d->salt++; }

/* the cell's inks, and how many px have each of those it has, the commonest first */
struct tally {
    u8 n, ink[WORLD_NINKS], count[WORLD_NINKS];
    u16 much[WORLD_NINKS]; /* and for the made groups (weigh): what those px count, 0 for what falls; */
    u32 fallen;            /* how many those are; */
    u32 near[2];           /* the inks near enough to the commonest one to draw it, a bit an ink */
};

static u32 fitted_cost(const struct landscape_view *v, u32 group, u32 i) {
    return world_cost[WORLD_COST_WORDS * (WORLD_FIXED * v->land + group) + (i >> 1)] >> 16 * (i & 1) & 0xFFFF;
}

static u32 group_cost(const volatile u32 *costs, const struct tally *t, u32 group, u32 bound) {
    const volatile u32 *row = costs + WORLD_COST_WORDS * group;
    u32 cost = 0;
    for (u32 j = 1; j <= t->n && cost <= bound; j++) {
        const u32 k = j == t->n ? 0 : j; /* the commonest last: the candidates are those that draw it well */
        cost += t->count[k] * (row[t->ink[k] >> 1] >> 16 * (t->ink[k] & 1) & 0xFFFF);
    }
    return cost;
}

/* The group that draws a cell best among those of its commonest ink, the lowest on a tie (tiles.canvas.choose). What the cell's
   last group would cost bounds the search, if that is a candidate too: most are given up after an ink or two. A last group that was
   made (tiles.live) gives its bound in *cost_of, and *cost_of stays over it if no fitted one comes within. */
static u32 choose(const struct landscape_view *v, const struct tally *t, u32 last, u32 *cost_of) {
    const volatile u32 *masks = &world_candidates[2 * (WORLD_NINKS * v->land + t->ink[0])], *costs = &world_cost[WORLD_FIXED * WORLD_COST_WORDS * v->land];
    const u32 half[2] = {masks[0], masks[1]};
    u32 best = last, least = *cost_of;
    if (last < WORLD_FIXED && half[last >> 5] >> (last & 31) & 1) least = group_cost(costs, t, last, least);
    for (u32 w = 0; w < 2; w++) {
        u32 g = 32 * w;
        for (u32 m = half[w]; m; m >>= 1, g++) {
            if (!(m & 1) || g == last) continue;
            const u32 cost = group_cost(costs, t, g, least);
            if (cost < least || (cost == least && g < best)) least = cost, best = g;
        }
    }
    *cost_of = least;
    return best;
}

/* ---- the groups made for the moment (tiles.live) */

/* how far ink j is from ink i in this world (how much a pixel of ink i counts here: world_own) */
static u32 apart_inks(const struct landscape_view *v, u32 i, u32 j) {
    return world_dist[WORLD_COST_WORDS * (WORLD_NINKS * v->land + i) + (j >> 1)] >> 16 * (j & 1) & 0xFFFF;
}

/* the value ink i takes under these four, the first of equals; how far off it is in *off */
static u32 value_of(const struct landscape_view *v, u32 i, const u8 *four, u32 *off) {
    u32 best = 0;
    *off = 0xFFFFFFFFu;
    for (u32 q = 0; q < LANDSCAPE_PER; q++)
        if (four[q] == i) return *off = 0, q; /* most are: no word of flash is read */
    for (u32 q = 0; q < LANDSCAPE_PER; q++) {
        const u32 d = apart_inks(v, i, four[q]);
        if (d < *off) *off = d, best = q;
    }
    return best;
}

/* and under any group (tiles.live.Display.values) */
static u32 value_under(const struct landscape_view *v, u32 i, u32 group) {
    u32 off;
    if (group >= WORLD_FIXED) return value_of(v, i, MADE[group - WORLD_FIXED], &off);
    return world_near[WORLD_NEAR_WORDS * (WORLD_FIXED * v->land + group) + (i >> 4)] >> 2 * (i & 15) & 3;
}

/* whether these four have the cell's commonest ink nearly enough to draw it */
static int may_draw(const struct tally *t, const u8 *four) {
    for (u32 q = 0; q < LANDSCAPE_PER; q++)
        if (t->near[four[q] >> 5] >> (four[q] & 31) & 1) return 1;
    return 0;
}

/* what the cell costs under these four, or something over bound; more than any cell does if they may not draw it */
static u32 made_cost(const struct landscape_view *v, const struct tally *t, const u8 *four, u32 bound) {
    u32 cost = 0, off;
    if (!may_draw(t, four)) return 0xFFFFFFFFu;
    for (u32 k = 0; k < t->n && cost <= bound; k++) {
        if (!t->much[k]) continue;
        value_of(v, t->ink[k], four, &off);
        cost += t->much[k] * off;
    }
    return cost;
}

/* Four inks for the cell: one after another, that which lowers its cost the most, among its WORLD_WEIGHED commonest; with fewer, the
   first again (tiles.live.own). */
static __attribute__((noinline)) void own_four(const struct landscape_view *v, const struct tally *t, u8 *four) {
    u16 d[WORLD_WEIGHED][WORLD_WEIGHED];
    u32 count[WORLD_WEIGHED], off[WORLD_WEIGHED], had = 0, n = 0;
    u8 those[WORLD_WEIGHED];
    for (u32 k = 0; k < t->n && n < WORLD_WEIGHED; k++) {
        if (!t->much[k]) continue;
        those[n] = t->ink[k], count[n] = t->much[k], off[n] = 1 << 16;
        for (u32 j = 0; j < n; j++) d[n][j] = d[j][n] = (u16)held((s32)apart_inks(v, those[n], those[j]));
        d[n][n] = 0, n++;
    }
    for (u32 q = 0; q < LANDSCAPE_PER; q++) {
        if (q >= n) {
            four[q] = four[0];
            continue;
        }
        u32 best = 0, least = 0xFFFFFFFFu;
        for (u32 j = 0; j < n; j++) {
            if (had >> j & 1) continue;
            u32 cost = 0;
            for (u32 i = 0; i < n; i++) cost += count[i] * (d[i][j] < off[i] ? d[i][j] : off[i]);
            if (cost < least) least = cost, best = j;
        }
        had |= 1u << best, four[q] = those[best];
        for (u32 i = 0; i < n; i++)
            if (d[i][best] < off[i]) off[i] = d[i][best];
    }
}

/* A frame's cells are next: a made group no cell shows is free again, and the cells that show one being cleared are drawn again. */
static void made_open(struct landscape_display *d) {
    u32 shown = 0;
    for (u32 c = 0; c < LANDSCAPE_CELLS; c++)
        if (PICK[c] >= WORLD_FIXED) shown |= 1u << (PICK[c] - WORLD_FIXED);
    for (u32 k = 0; k < WORLD_LIVE; k++)
        if (!(shown >> k & 1)) gain[k] = 0;
    clearing &= shown;
    if (!clearing) return;
    for (u32 c = 0; c < LANDSCAPE_CELLS; c++)
        if (PICK[c] >= WORLD_FIXED && clearing >> (PICK[c] - WORLD_FIXED) & 1) d->hash[c] = 0;
}

/* what the made groups are weighed by, read once a cell (a word of flash each) */
static void weigh(const struct landscape_view *v, struct tally *t) {
    const volatile u32 *near = &world_akin[2 * (WORLD_NINKS * v->land + t->ink[0])];
    t->near[0] = near[0], t->near[1] = near[1];
    t->fallen = 0;
    for (u32 k = 0; k < t->n; k++) {
        const int falls = t->ink[k] == I(RAIN);
        t->much[k] = (u16)held(falls ? 0 : (s32)(t->count[k] * (world_own[t->ink[k]] & 0xFFFF)));
        if (falls) t->fallen = t->count[k];
    }
}

/* The group a cell is drawn with, fitted or made, one made for it now perhaps (tiles.live.Display._draws); *again: it is to be
   drawn again in the next frame, for a group it has asked for. */
static u32 group_of(const struct landscape_view *v, struct tally *t, u32 last, u32 *again) {
    u32 cost = 0xFFFFFFFFu, least = WORLD_LIVE, mine = cost; /* mine: what the made group it has costs it now */
    const u32 had = last >= WORLD_FIXED && !(clearing >> (last - WORLD_FIXED) & 1);
    if (had) { /* it bounds the search of the fitted ones, where what falls counts as well */
        weigh(v, t);
        mine = made_cost(v, t, MADE[last - WORLD_FIXED], cost);
        if (mine != cost) cost = (mine > WORLD_WORTH ? mine : WORLD_WORTH) + 1 + t->fallen * WORLD_FURTHEST;
    }
    u32 best = choose(v, t, last, &cost);
    if (best < WORLD_FIXED) /* what it costs as the made ones are weighed */
        for (u32 k = 0; k < t->n; k++) {
            const u32 i = t->ink[k];
            if (i == I(RAIN)) cost -= t->count[k] * fitted_cost(v, best, i);
            else if ((i < 32 ? WORLD_LIVELY_LOW >> i : WORLD_LIVELY_HIGH >> (i - 32)) & 1) cost += (world_own[i] >> 16) * t->count[k] * fitted_cost(v, best, i);
        }
    *again = 0;
    if (cost <= WORLD_WORTH) return best; /* drawn well enough: it needs none of the others */
    if (!had) weigh(v, t);
    for (u32 k = 0; k < WORLD_LIVE; k++) {
        if (clearing >> k & 1) continue;
        if (least == WORLD_LIVE || gain[k] < gain[least]) least = k;
        if (!gain[k]) continue;
        const u32 its = k + WORLD_FIXED == last ? mine : made_cost(v, t, MADE[k], cost);
        if (its < cost) best = WORLD_FIXED + k, cost = its;
    }
    if (least == WORLD_LIVE) return best;
    const u32 claim = gain[least] * WORLD_CLAIMS >> 2, bar = claim > WORLD_WORTH ? claim : WORLD_WORTH;
    if (cost <= bar) return best;
    u8 four[LANDSCAPE_PER];
    own_four(v, t, four);
    const u32 its = made_cost(v, t, four, cost);
    if (its >= cost || cost - its <= bar) return best;
    if (gain[least]) { /* none is free */
        *again = 1, clearing |= 1u << least;
        return best;
    }
    gain[least] = cost - its;
    const u8(*colours)[3] = (const u8(*)[3])GRAM(ECO_COLOURS_AT);
    for (u32 q = 0; q < LANDSCAPE_PER; q++) {
        const u8 *rgb = colours[four[q]];
        MADE[least][q] = four[q];
        canvas_palette(LANDSCAPE_PER * (WORLD_FIXED + least) + q, rgb[0], rgb[1], rgb[2]);
    }
    return WORLD_FIXED + least;
}

static void tally_of(const u8 *ink, struct tally *t) {
    u8 count[WORLD_NINKS];
    for (u32 i = 0; i < WORLD_NINKS; i++) count[i] = 0;
    for (u32 i = 0; i < LANDSCAPE_CH * LANDSCAPE_CW; i++) count[ink[i]]++;
    t->n = 0;
    for (u32 i = 0; i < WORLD_NINKS; i++) {
        if (!count[i]) continue;
        u32 k = t->n++;
        for (; k && t->count[k - 1] < count[i]; k--) t->count[k] = t->count[k - 1], t->ink[k] = t->ink[k - 1];
        t->count[k] = count[i], t->ink[k] = (u8)i;
    }
}

static struct world_cell cells[LANDSCAPE_SLICE]; /* those being drawn together */

/* The cells' glyphs, from their inks: cell which[k] of the canvas from cells[k]. A cell shows one of the solid glyphs, or a
   private one loaded into a free slot first, its old slot freed after; one that finds no slot waits a frame (tiles.canvas). */
static __attribute__((noinline)) void show_cells(const struct landscape_view *v, struct landscape_display *d, const u32 *which, u32 n) {
    u8 g[LANDSCAPE_GLYPH_BYTES], near[WORLD_NINKS];
    for (u32 k = 0; k < n; k++) {
        const u32 c = which[k], h = row_hash[c % LANDSCAPE_COLS]; /* a slice is of one row */
        const u8 *ink = cells[k].ink;
        struct tally t;
        tally_of(ink, &t);
        u32 again;
        const u32 best = group_of(v, &t, PICK[c], &again);
        for (u32 j = 0; j < t.n; j++) near[t.ink[j]] = (u8)held((s32)value_under(v, t.ink[j], best));
        u32 v0 = near[ink[0]], solid = 1;
        const u8 *from = ink;
        for (u32 i = 0; i < LANDSCAPE_GLYPH_BYTES; i++, from += 4) { /* four pixels a byte, the first in its top bits */
            u32 b = (u32)near[from[0]] << 6 | (u32)near[from[1]] << 4 | (u32)near[from[2]] << 2 | near[from[3]];
            if (b != v0 * 0x55) solid = 0;
            g[i] = (u8)b;
        }
        u32 old = d->code[c], code;
        if (solid) code = code_of(v0);
        else {
            u32 w = 0;
            while (w < (LANDSCAPE_PRIVATE + 31) / 32 && !d->free[w]) w++;
            if (w == (LANDSCAPE_PRIVATE + 31) / 32) continue; /* no free slot: the cell waits a frame */
            u32 b = 0;
            while (!(d->free[w] >> b & 1)) b++;
            d->free[w] &= ~(1u << b);
            code = code_of(LANDSCAPE_PER + 32 * w + b);
            canvas_glyph(code, g);
        }
        canvas_cell(c, code, best);
        d->code[c] = (u16)code, d->hash[c] = h;
        if (old != 0xFFFF && index_of(old) >= LANDSCAPE_PER) {
            u32 i = index_of(old) - LANDSCAPE_PER;
            d->free[i >> 5] |= 1u << (i & 31);
        }
        PICK[c] = (u8)best; /* only now: a cell that found no slot shows its last group yet */
        if (again) d->hash[c] = 0;
    }
}

/* The cells of a slice that need it are drawn together, a pass at a time: a pass's code lies together and fits the CPU's 8 KB of
   instruction cache, a whole cell's does not, and a line of it from flash costs ~860 cycles. */
void picture_cells(u32 first, u32 end) {
    const struct landscape_view *v = &view;
    struct landscape_display *d = &display;
    for (u32 from = first; from < end; from += LANDSCAPE_SLICE) {
        u32 which[LANDSCAPE_SLICE], n = 0;
        for (u32 c = from; c < from + LANDSCAPE_SLICE && c < end; c++) {
            const u32 row = c / LANDSCAPE_COLS, col = c - row * LANDSCAPE_COLS;
            if (row_made != row + 1) row_signatures(v, row, d->salt);
            if (d->code[c] != 0xFFFF && row_hash[col] == d->hash[c]) continue; /* made of the same: the same inks */
            cells[n].x0 = SV(CW) * (s32)col, cells[n].y0 = SV(CH) * (s32)row;
            which[n++] = c;
        }
        for (u32 k = 0; k < n; k++) front_cell(v, &cells[k]);
        for (u32 k = 0; k < n; k++) back_cell(v, &cells[k]);
        if (n) show_cells(v, d, which, n);
    }
}

/* ------------------------------------------------------------------ the rest of picture.h */

void picture_step(void) { gait_step(); }
void picture_forget(void) { gait_forget(); }
void picture_reset(void) { landscape_reset(&display), row_made = 0; }
void picture_glyphs(void) { landscape_setup(); }
void picture_again(void) { landscape_forget(&display), row_made = 0; }
void picture_palette(void) { landscape_palette(&view, &display); }
void picture_open(void) { row_made = 0, display.still = 1, made_open(&display); }
u32 picture_hash(u32 c) { return display.hash[c]; }
