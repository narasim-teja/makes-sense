/* What stands before the land in the worlds' pictures, painted into the cell from the front back: rain or snow, the near grass,
   the framing trees, seeds in the air, then lane by lane the animals and the plants, then the flyers (tiles.worlds.inks, paint,
   plants; tests/test_chip_worlds.py holds every pixel equal).

   Whatever is painted first stays: a pixel is written only while it is NONE. A plant is a shape, a shape parts (Cone, Stem,
   Frond, Blob: tiles.worlds), painted from the last to the first, by the rows or columns they cover in the cell. */
#include "worlds.h"

#define MEMOS 0
#include "landscape_arith.h"
#include "landscape_ground.h"

static struct world_cell *cell; /* the one being painted */
struct world_box framing[WORLD_MOST_FRAME];
static u8 blades[LANDSCAPE_TEX_W]; /* the near grass's height, which repeats across */

int snowy(s32 c) { return COLUMN(c, SNOW) > WS(SNOWY); }

/* the ink a..b of row y, where the cell has them and nothing yet covers them */
static void span(s32 y, s32 a, s32 b, u32 ink) {
    u8 *row = cell->ink + SV(CW) * (y - cell->y0) - cell->x0;
    for (s32 x = imax(a, cell->x0); x <= imin(b, cell->x0 + SV(CW) - 1); x++)
        if (row[x] == NONE) row[x] = (u8)ink;
}

static void dot(s32 x, s32 y, u32 ink) {
    const s32 i = x - cell->x0, j = y - cell->y0;
    if (i < 0 || i >= SV(CW) || j < 0 || j >= SV(CH)) return;
    u8 *to = &cell->ink[SV(CW) * j + i];
    if (*to == NONE) *to = (u8)ink;
}

/* ------------------------------------------------------------------ shapes */

/* what a shape is painted with and where (tiles.worlds.paint) */
struct stand {
    s32 cx, base, h, inv, flip, sunny; /* inv: 65536 / h; sunny: -1 with the sun to its left, else 1 */
    s32 x0, x1, y0, y1;                /* the cell's part of the room it may take */
    u32 seed;
    u8 ink[4]; /* body, lit, second, wood */
};
enum { BODY, LIT, SECOND, WOODEN };

static void cone(const struct stand *s) {
    const s32 tiers = imax(5, s->h / 10), hw16 = (s->h * 56) >> 4, tw = imax(1, s->h / 40);
    for (s32 y = s->y0; y <= s->y1; y++) {
        if (y > s->base) {
            if (y <= s->base + ((s->h * 15) >> 8)) span(y, imax(s->cx - tw, s->x0), imin(s->cx + tw, s->x1), s->ink[WOODEN]);
            continue;
        }
        const s32 width = cone_width(y, s->base, s->h, s->inv, tiers, hw16, s->seed);
        if (width < 0) continue;
        const s32 wide = width >> 4;
        if (wide) dot(s->cx + s->sunny * wide, y, s->ink[LIT]); /* the edge the light is on */
        span(y, s->cx - wide, s->cx + wide, s->ink[BODY]);
    }
}

static void stem(const struct stand *s, const volatile s16 *p) {
    const s32 low = (p[2] * s->h) >> 8, high = (p[3] * s->h) >> 8;
    const u32 body = s->ink[p[8]], lit = s->ink[p[9]];
    for (s32 y = imax(s->y0, s->base - high); y <= imin(s->y1, s->base - low); y++) {
        const s32 k = s->base - y, kq = imax(k * s->inv, 0) >> 8;
        const s32 mid = s->cx + ((s->flip * s->h * (p[1] + ((p[5] * kq) >> 8) + ((p[6] * kq * kq) >> 16))) >> 8);
        const s32 w = (s->h * ((p[4] * (65536 - p[7] * kq)) >> 8)) >> 16;
        const s32 wide = k < high ? w : imin(w, imax(w, 1) - 1), a = imax(mid - wide, s->x0), b = imin(mid + wide, s->x1);
        if (a > b) continue;
        if (p[8] != p[9] && w > 0) {
            const s32 from = w - (w >> 2);
            if (p[10] && w > 2 && y % 5 < 3 && mid >= a && mid <= b) dot(mid, y, lit);
            if (s->sunny > 0) span(y, imax(a, mid + from), b, lit);
            else span(y, a, imin(b, mid - from), lit);
        }
        span(y, a, b, body);
    }
}

static void frond(const struct stand *s, const volatile s16 *p) {
    const s32 side = p[3] > 0 ? s->flip : -s->flip, reach = imax(1, (iabs(p[3]) * s->h) >> 8);
    const s32 root = s->cx + ((s->flip * p[1] * s->h) >> 8), from = s->base - ((p[2] * s->h) >> 8);
    const u32 body = s->ink[p[8]], lit = s->ink[p[9]];
    const s32 a = side > 0 ? root : root - reach, b = side > 0 ? root + reach : root;
    for (s32 x = imax(a, s->x0); x <= imin(b, s->x1); x++) {
        const s32 u = (((x - root) * side) << 8) / reach;
        const s32 mid = from - ((s->h * ((p[4] * u - ((p[5] * u * u) >> 8)) >> 8)) >> 8);
        const s32 w = ((s->h * p[6] * (256 - ((p[7] * u) >> 8))) >> 16) + 1;
        for (s32 y = imax(mid - w, s->y0); y <= imin(mid + w, s->y1); y++) {
            if (y < mid) dot(x, y, p[8] != p[9] ? lit : body);
            else if (!p[10] || (x + y) & 3) dot(x, y, body);
        }
    }
}

static void blob(const struct stand *s, const volatile s16 *p) {
    const s32 bx = s->cx + ((s->flip * p[1] * s->h) >> 8), by = s->base - ((p[2] * s->h) >> 8);
    const s32 rx = imax(2, (p[3] * s->h) >> 8), ry = imax(1, (p[4] * s->h) >> 8);
    const s32 lx = bx + s->sunny * (rx >> 2), ly = by - ((ry * 9) >> 5), qx = imax(1, (rx * 3) >> 2), qy = imax(1, (ry * 5) >> 3);
    const s32 a = imax(bx - rx + 1, s->x0), b = imin(bx + rx - 1, s->x1), ry2 = ry * ry, qy2 = qy * qy;
    if (a > b) return;
    for (s32 y = imax(imax(by - ry + 1, s->y0), 0); y <= imin(imin(by + ry - 1, s->base), s->y1); y++) {
        /* on this row a px is inside while its distance across, squared, times ry2 is under this */
        const s32 in = rx * rx * (ry2 - (y - by) * (y - by)), ay = iabs(y - ly), shone = ay < qy ? qx * qx * (qy2 - ay * ay) : 0;
        u8 *row = cell->ink + SV(CW) * (y - cell->y0) - cell->x0;
        for (s32 x = a; x <= b; x++) {
            if (row[x] != NONE || (x - bx) * (x - bx) * ry2 >= in) continue;
            const s32 dx = iabs(x - lx);
            u32 ink = s->ink[BODY];
            if (dx < qx && dx * dx * qy2 < shone) {
                ink = s->ink[LIT];
                if (p[5] && (s32)(hash3(s->seed, WORLD_TWIG, (u32)(((y >> 1) << 9) + (x >> 1))) >> 24) < p[5]) ink = s->ink[SECOND];
            }
            row[x] = (u8)ink;
        }
    }
}

/* parts first .. first + n - 1 of the row, the last of them on top */
static void paint(struct stand *s, s32 first, s32 n) {
    s->x0 = imax(cell->x0, s->cx - s->h - 4), s->x1 = imin(cell->x0 + SV(CW) - 1, s->cx + s->h + 4);
    s->y0 = imax(cell->y0, s->base - s->h - 4), s->y1 = imin(cell->y0 + SV(CH) - 1, s->base + (s->h >> 4) + 2);
    if (s->x0 > s->x1 || s->y0 > s->y1) return;
    s->inv = 65536 / s->h;
    for (s32 k = first + n - 1; k >= first; k--) {
        const volatile s16 *p = ART_LIST(PARTS, k);
        if (p[0] == 0) cone(s);
        else if (p[0] == 1) stem(s, p);
        else if (p[0] == 2) frond(s, p);
        else blob(s, p);
    }
}

/* ------------------------------------------------------------------ plants */

static u32 kind_of(const struct world_plant *p) { return (p->look & LOOK_KIND) + 1u; }
static const volatile s16 *shape_of(const struct world_plant *p) { return kind_of(p) == LANDSCAPE_TREE ? &ART(TREE) : &ART(SHRUB); }
static int is_shape(const struct world_plant *p) { return kind_of(p) >= LANDSCAPE_BUSH; }

s32 plant_rise(const struct world_plant *p) { return is_shape(p) ? ((shape_of(p)[5] * p->h) >> 8) + 3 : p->h + 1; }
s32 plant_sink(const struct world_plant *p) { return is_shape(p) && shape_of(p)[6] ? ((shape_of(p)[6] * p->h) >> 8) + 2 : 0; }

static void plant(const struct landscape_view *v, const struct world_plant *p) {
    const s32 x0 = 6 * p->c + 3, base = p->base, h = p->h;
    const u32 kind = kind_of(p), wilts = p->look & LOOK_WILTS;
    const u32 leaf = wilts ? I(WILT) : I(LEAF), dark = wilts ? I(WILT) : I(LEAF_DARK);
    if (kind == LANDSCAPE_GRASS) { /* tiles.landscape.grass: three blades */
        for (s32 j = -1; j <= 1; j++)
            for (s32 k = 0; k < imax(1, h - (j < 0 ? 1 : 2 * j)); k++) dot(x0 + 2 * j + ((j * k) >> 2), base - k, leaf);
        return;
    }
    if (kind == LANDSCAPE_FLOWER) { /* tiles.landscape.flower: three stems, the last on top */
        const u32 petal = p->look & LOOK_OTHER ? I(BLOOM_GOLD) : I(BLOOM_RED), grown = p->look & LOOK_GROWN;
        for (s32 j = SV(FLOWER_HEADS) - 1; j >= 0; j--) {
            const s32 x = x0 + landscape_heads[2 * j], hh = h - landscape_heads[2 * j + 1], top = base - hh;
            dot(x, top, grown ? I(BLOOM_CORE) : leaf);
            if (grown) dot(x - 1, top, petal), dot(x + 1, top, petal), dot(x, top - 1, petal), dot(x, top + 1, petal);
            for (s32 k = 0; k < hh; k++) dot(x, base - k, dark);
        }
        return;
    }
    const volatile s16 *shape = shape_of(p);
    const u32 snow = p->look & LOOK_SNOWY, lit = snow ? I(SNOW_LIT) : leaf;
    const u32 second = kind == LANDSCAPE_TREE ? (wilts | snow ? lit : WI(LEAF_LIT)) : p->look & LOOK_GROWN ? (u32)ART(BERRIES) : lit;
    struct stand s;
    s.cx = x0, s.base = base, s.h = h, s.flip = p->look & LOOK_OTHER ? 1 : -1, s.sunny = v->sx < x0 ? -1 : 1, s.seed = v->seed + p->c;
    s.ink[BODY] = (u8)held((s32)dark), s.ink[LIT] = (u8)held((s32)lit), s.ink[SECOND] = (u8)held((s32)second), s.ink[WOODEN] = (u8)ART(WOOD);
    paint(&s, shape[0], shape[1]);
}

/* ------------------------------------------------------------------ what moves */

static void sprite(const struct landscape_sprite *e) { /* tiles.landscape.stamp */
    const s32 ia = imax(0, cell->x0 - e->x0), ib = imin(e->wide, cell->x0 + SV(CW) - e->x0) - 1;
    const s32 ja = imax(0, cell->y0 - e->y0), jb = imin(e->rows, cell->y0 + SV(CH) - e->y0) - 1;
    if (ia > ib || ja > jb) return;
    const u32 inks = world_sprite_inks[e->inks], words = e->wide > 16 ? 2 : 1;
    const s32 first = e->flip ? e->wide - 1 - ib : ia, last = e->flip ? e->wide - 1 - ia : ib; /* the pose's own columns */
    u8 *to = cell->ink + SV(CW) * (e->y0 + ja - cell->y0) + (e->x0 - cell->x0);
    for (s32 j = ja; j <= jb; j++, to += SV(CW)) {
        const u32 at = e->first + words * (u32)j;
        u32 w = world_pose_rows[at + (u32)(first >> 4)] >> 2 * (first & 15);
        for (s32 i = first; i <= last; i++, w >>= 2) {
            if (i > first && !(i & 15)) w = world_pose_rows[at + 1];
            if (!(w & 3)) continue;
            u8 *px = &to[e->flip ? e->wide - 1 - i : i];
            if (*px == NONE) *px = (u8)(inks >> 8 * ((w & 3) - 1));
        }
    }
}

static void sprites_in(const struct landscape_view *v, u32 lane) {
    for (s32 k = (s32)v->nsprites - 1; k >= 0; k--)
        if (v->sprites[k].lane == lane) sprite(&v->sprites[k]);
}

/* ------------------------------------------------------------------ the frame's front */

/* Whether cell c holds some of what falls, and how far it is shifted there (tiles.landscape.falling) */
int falls_here(const struct landscape_view *v, u32 c, u32 *across, u32 *down) {
    const u32 own = hash3(v->seed, LANDSCAPE_L_RAIN, c) >> 30, h = hash3(v->seed + (v->t + own) / LANDSCAPE_RAIN_BEAT, LANDSCAPE_L_RAIN, c);
    *across = (h >> 8) % 6, *down = (h >> 16) % LANDSCAPE_CH;
    return (s32)(h & 127) < v->density;
}

static void falling(const struct landscape_view *v) {
    u32 across, down;
    if (!falls_here(v, (u32)(cell->y0 / SV(CH) * SV(COLS) + cell->x0 / SV(CW)), &across, &down)) return;
    for (s32 j = 0; j < SV(CH); j++) {
        const s32 fallen = j + (s32)down >= SV(CH) ? j + (s32)down - SV(CH) : j + (s32)down;
        for (s32 i = 0; i < SV(CW); i++) {
            if (v->warmth >= WS(FROST)) { /* a streak (tiles.landscape.rain_part) */
                const s32 u = i + ((j * 43) >> 7) + (s32)across; /* j / 3; then u % 6 for u < 24 */
                if (fallen < 6 && u == 6 * ((u * 43) >> 8)) cell->ink[SV(CW) * j + i] = I(RAIN);
            } else { /* flakes */
                const s32 u = (i + 2 * (s32)across) % SV(CW);
                if ((u < 2 && fallen < 2) || (u == 7 && fallen == 10)) cell->ink[SV(CW) * j + i] = I(SNOW_LIT);
            }
        }
    }
}

static void near_grass(const struct landscape_view *v) { /* tiles.landscape.near_grass */
    const int white = v->white >= WORLD_WHITE;
    const u32 blade = white ? I(SNOW_DARK) : (u32)art[WORLD_A_BLADES], root = white ? I(SNOW_DARK) : (u32)art[WORLD_A_BLADES + 1];
    for (s32 y = imax(cell->y0, H - SV(NEAR_ROWS)); y < cell->y0 + SV(CH); y++) {
        const s32 k = H - 1 - y, x0 = cell->x0 - ((v->lean * k * k) >> 8);
        for (s32 i = x0 & 1; i < SV(CW); i += 2) {
            const s32 high = blades[tex_x(x0 + i)];
            if (k < high) dot(cell->x0 + i, y, k < high - 2 ? blade : root);
        }
    }
}

void front_land(const struct landscape_view *v) {
    for (s32 t = 0; t < SV(TEX_W); t++)
        blades[t] = (u8)(4 + ((noise(v->seed, LANDSCAPE_L_BLADE, (t + OFF) * 16, 7) * 10) >> 8) + ((noise(v->seed, LANDSCAPE_L_BLADE + 1, (t + OFF) * 16, 4) * 6) >> 8));
    for (s32 k = 0; k < WS(MOST_FRAME); k++) {
        const volatile s16 *f = ART_LIST(FRAME, k);
        const s32 cx = f[7], base = f[8], h = f[9], reach = ((f[4] * h) >> 8) + 3;
        struct world_box *b = &framing[k];
        b->x0 = (s16)(cx - reach), b->x1 = (s16)(cx + reach), b->y0 = (s16)(base - ((f[5] * h) >> 8) - 3), b->y1 = (s16)(base + ((f[6] * h) >> 8) + 2);
        if (k >= COUNT_OF(FRAME)) b->x0 = 1, b->x1 = 0; /* this world has fewer: nowhere */
    }
}

static int meets(s32 x0, s32 x1, s32 y0, s32 y1) {
    return x0 < cell->x0 + SV(CW) && x1 >= cell->x0 && y0 < cell->y0 + SV(CH) && y1 >= cell->y0;
}

static void frame_trees(const struct landscape_view *v) {
    for (s32 k = COUNT_OF(FRAME) - 1; k >= 0; k--) {
        const struct world_box *b = &framing[k];
        if (!meets(b->x0, b->x1, b->y0, b->y1)) continue;
        const volatile s16 *f = ART_LIST(FRAME, k);
        const u32 rim = snowy(imin(SV(NCOLS) - 1, div6(f[7]))) ? I(SNOW_LIT) : I(PINE_RIM);
        struct stand s;
        s.cx = f[7], s.base = f[8], s.h = f[9], s.flip = f[7] < W / 2 ? -1 : 1, s.sunny = v->sx < f[7] ? -1 : 1, s.seed = v->seed + 300 + (u32)k;
        s.ink[BODY] = I(PINE), s.ink[LIT] = (u8)held((s32)rim), s.ink[SECOND] = (u8)held((s32)rim), s.ink[WOODEN] = I(TRUNK);
        paint(&s, f[0], f[1]);
    }
}

struct plants_here { u8 n, j[LANDSCAPE_NCOLS]; }; /* the plants that may show in the cell, in the rule's order */

static void plants_of_cell(const struct landscape_view *v, struct plants_here *here) {
    here->n = 0;
    for (u32 j = 0; j < v->nplants; j++) {
        const struct world_plant *p = &PLANTS[j];
        const s32 x = 6 * p->c + 3;
        if (meets(x - p->reach, x + p->reach, p->base - plant_rise(p), p->base + plant_sink(p))) here->j[here->n++] = (u8)j;
    }
}

/* a lane's animals, then its plants */
static void lane_in(const struct landscape_view *v, const struct plants_here *here, s32 lane) {
    sprites_in(v, (u32)lane);
    for (s32 j = here->n - 1; j >= 0; j--) {
        const struct world_plant *p = &PLANTS[here->j[j]];
        if ((p->look >> LOOK_LANE & 3) == lane) plant(v, p);
    }
}

static void cell_open(struct world_cell *at) {
    cell = at;
    for (u32 i = 0; i < LANDSCAPE_CH * LANDSCAPE_CW; i++) cell->ink[i] = NONE;
}

void front_cell(const struct landscape_view *v, struct world_cell *at) {
    cell_open(at);
    if (v->density) falling(v);
    if (cell->y0 + SV(CH) > H - SV(NEAR_ROWS)) near_grass(v);
    frame_trees(v);
    sprites_in(v, LANDSCAPE_LANE_AIR);
    struct plants_here here;
    plants_of_cell(v, &here);
    for (s32 lane = SV(NLANES) - 1; lane >= 0; lane--) lane_in(v, &here, lane);
    sprites_in(v, LANDSCAPE_LANE_BIRDS);
}
