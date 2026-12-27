/* The model's step in integers: tiles.ecointeger's rule in C (the Python is the reference; tests/test_chip_net.py holds them equal,
   every word of the state). Shares are at 2**24, places in px at 2**16, climates and traits at 2**14. A network's first
   layer reads 16-bit features, each from its natural fixed point shifted by the layer's in_shift; hidden activations are
   8-bit; every output is ((acc >> pre, rounded, within +-2**sat) * m + b) >> shift, rounded, within its range. Weights are
   copied from the blob in flash into WBUF a chunk of rows at a time, with their requantisation into PBUF, so every weight
   is read from flash once a step.

   A step runs in stages (eco_stage, the order of tiles.chip.plan.STAGES). Each part of the state is written once nothing
   later reads its old value: the columns after the creatures have sensed them, the creatures and the globals last. */
#include "eco_net.h"

#define U8P(a) ((u8 *)GRAM(a))
#define S8P(a) ((s8 *)GRAM(a))
#define U16P(a) ((u16 *)GRAM(a))
#define S16P(a) ((s16 *)GRAM(a))
#define U32P(a) ((u32 *)GRAM(a))
#define S32P(a) ((s32 *)GRAM(a))
/* chip.h's constants are unsigned: S() where one meets a signed value */
#define S(v) ((s32)(v))
#define ONE (1 << ECO_Q)
#define P1 (1 << ECO_PX)
#define T1 (1 << ECO_TQ)

/* the step's own words: a slot's (tiles.chip.plan.SLOT), and slots as bits */
#define SLOT(k, f) S32P(ECO_SLOT_AT)[ECO_SLOT_WORDS * (k) + (f)]
#define EATS(k) U16P(ECO_EATS_AT)[k]
#define THERE U32P(ECO_MASKS_AT)[0]
#define ALIVE U32P(ECO_MASKS_AT)[1]
#define CAUGHT_BEFORE U32P(ECO_MASKS_AT)[2]
#define ALL ((1u << ECO_SLOTS) - 1)
#define NOBODY ECO_SLOTS
#define NOISE_COLUMNS ECO_NOISE_GLOBAL
#define NOISE_SLOTS (NOISE_COLUMNS + ECO_COLS * ECO_NOISE_COLUMN)

/* ------------------------------------------------------------------ arithmetic */

#include "net_arith.h"

static s32 size(s32 a) { return a < 0 ? -a : a; }

/* the class a 24-bit draw picks from n logits, every class but the current one less `rare` (tiles.ecointeger.draw) */
static u32 choose(const s32 *logits, u32 n, u32 current, s32 rare, u32 u) {
    s32 z[ECO_KINDS];
    for (u32 k = 0; k < n; k++) z[k] = logits[k] - (k == current ? 0 : rare);
    return decide(z, n, u);
}

/* the step's draws (tiles.ecosystem.noise) */
static u32 draw(u32 i) { return draw24(WORLD(ECO_W_SEED), WORLD(ECO_W_T), i); }
/* the model's own (tiles.chip.state.decisions) */
static u32 decision(u32 i) { return draw24(WORLD(ECO_W_SEED) ^ ECO_DECISION_SALT, WORLD(ECO_W_T), i); }

/* the sine of a turn at 2**16, at 2**TQ: a quarter wave of steps, a line between them (tiles.ecointeger.sine) */
static s32 sine_step(u32 k) {
    u32 q = k / ECO_QUARTER & 3, r = k % ECO_QUARTER;
    s32 v = bh(ECO_OFF_QUARTER + 2 * (q & 1 ? ECO_QUARTER - r : r));
    return q < 2 ? v : -v;
}
s32 eco_sine(u32 turn) {
    s32 a = sine_step(turn >> 4);
    return a + (((sine_step((turn >> 4) + 1) - a) * S(turn & 15)) >> 4);
}
u32 eco_turn(u32 period) { return (WORLD(ECO_W_T) % period * 65536 + period / 2) / period; }

/* ------------------------------------------------------------------ the world */

void eco_creature(u32 slot, struct eco_creature *out) {
    const u32 *w = U32P(ECO_CREATURE_AT) + ECO_CREATURE_WORDS * slot;
    u32 low = w[1];
    out->x = S(w[0]);
    out->energy = S(low) >> ECO_ENERGY_SHIFT;
    out->who = low & ((1u << ECO_MODE_SHIFT) - 1);
    out->mode = low >> ECO_MODE_SHIFT & 7;
    out->alive = w[2] & 1;
    out->age = w[2] >> 1;
    out->heading = !out->alive ? 0 : low >> ECO_LEFT_SHIFT & 1 ? -1 : 1;
}

static void creature_put(u32 slot, const struct eco_creature *c) {
    u32 *w = U32P(ECO_CREATURE_AT) + ECO_CREATURE_WORDS * slot, left = c->heading < 0;
    w[0] = c->alive ? (u32)c->x : 0;
    w[1] = c->alive ? (u32)c->energy << ECO_ENERGY_SHIFT | left << ECO_LEFT_SHIFT | c->mode << ECO_MODE_SHIFT | c->who : 0;
    w[2] = c->alive ? c->age << 1 | 1 : 0;
}

static u32 column_at(s32 x) { return x < 0 ? 0 : (u32)mn(x / S(ECO_COLUMN_PX), ECO_COLS - 1); }

static s32 lowest_ground(void) {
    s32 low = GROUND(0);
    for (u32 c = 1; c < ECO_COLS; c++) low = mx(low, GROUND(c));
    return low;
}

u32 eco_third_from(void) {
    u32 third = WORLD(ECO_W_T) % ECO_THIRDS;
    return (third * ECO_COLS + ECO_THIRDS - 1) / ECO_THIRDS;
}
u32 eco_third_count(void) {
    u32 third = WORLD(ECO_W_T) % ECO_THIRDS;
    return ((third + 1) * ECO_COLS + ECO_THIRDS - 1) / ECO_THIRDS - eco_third_from();
}

/* ------------------------------------------------------------------ features */

/* Features are written as natural integers through a pen, which shifts each by its own in_shift into 16 bits. */
struct pen {
    s16 *at;
    const s8 *shift;
};
static void put(struct pen *p, s32 v) {
    *p->at++ = (s16)clamp(rshift(v, *p->shift++), -S(ECO_I16), S(ECO_I16));
}
static void ramp(struct pen *p, s32 v, s32 width) { put(p, clamp(v, -width, width)); }
static void fine(struct pen *p, s32 v) {
    put(p, v);
    put(p, clamp(v, 0, ONE >> 4));
    put(p, clamp(v, 0, ONE >> 8));
}
static void thermometer(struct pen *p, s32 v) {
    const s32 step = ONE / S(ECO_LEVELS);
    for (u32 k = 0; k < ECO_LEVELS; k++) put(p, clamp(v - S(k) * step, 0, step));
}
static void under(struct pen *p, s32 ground) {
    s32 d = ground - GLOB(WATER);
    put(p, clamp(d - P1 / 2, 0, P1));
    put(p, clamp(d - 5 * P1 / 2, 0, P1));
    ramp(p, d, 20 * P1);
}
static void onehot(struct pen *p, u32 k, u32 n) {
    for (u32 i = 0; i < n; i++) put(p, i == k);
}
static void draws(struct pen *p, u32 first, u32 n) {
    for (u32 i = 0; i < n; i++) put(p, S(draw(first + i)));
    for (u32 i = 0; i < n; i++) {
        u32 u = draw(first + i);
        put(p, ilog(u ? u : 1));
    }
}

/* ------------------------------------------------------------------ layers */

/* A layer's descriptor, copied out of flash (where each field read costs ~166 cycles) into the frame once, each field at
   its own width (a whole-struct copy moves words, and the AEON's byte order differs from the compiler's: cpu.h). */
static void layer_of(u32 l, struct eco_layer *d) {
    const struct eco_layer *s = &eco_layers[l];
    d->w = s->w, d->ws = s->ws, d->in = s->in, d->rq = s->rq, d->outputs = s->outputs, d->own = s->own;
    d->inputs = s->inputs, d->step = s->step, d->stride = s->stride, d->shared_stride = s->shared_stride;
    d->chunk = s->chunk, d->shared_chunk = s->shared_chunk, d->taps = s->taps, d->wide = s->wide, d->first = s->first;
    d->ends = s->ends;
}

/* the shifts of a layer's own features into RAM */
static void in_shift(u32 l) {
    const struct eco_layer *s = &eco_layers[l];
    load(ECO_IN_SHIFT_AT, s->in, s->own);
}

/* Sums of w[i] x[i], n a multiple of 4 (a row's padding has weights of 0): a kind of weight and input each. */
#define SUM(name, weight, input)                                                                                       \
    static s32 name(const weight *w, const input *x, u32 n) {                                                          \
        s32 acc = 0;                                                                                                   \
        for (const weight *end = w + n; w != end; w += 4, x += 4)                                                      \
            acc += w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];                                              \
        return acc;                                                                                                    \
    }
SUM(sum_hidden, s8, u8)
SUM(sum_wide, s16, u8)
SUM(sum_features, s8, s16)

/* A wide layer on 16-bit features: its weights' high bytes and low bytes summed apart, each within 32 bits, and added
   after the pre-shift (tiles.integer.Layer). */
static s32 sum_split(const s16 *w, const s16 *x, u32 n, s32 pre) {
    s32 hi = 0, lo = 0;
    for (u32 i = 0; i < n; i++) {
        s32 v = w[i];
        hi += (v >> 8) * x[i];
        lo += (v & 255) * x[i];
    }
    return rshift(hi, pre - 8) + rshift(lo, pre);
}

/* Rows of a layer, those whose bit is set in `rows`: row r's inputs from x + r step, its outputs in place r of `out`. The
   shared part's sums, if the layer reads it, are at `sums`, or for the row `edge` ECO_WIDTH words on (shared_sums). */
#define NO_EDGE 32
static void dense(u32 l, u32 rows, u32 x, u32 out, u32 sums, u32 edge) {
    struct eco_layer L;
    layer_of(l, &L);
    for (u32 o0 = 0; o0 < L.outputs; o0 += L.chunk) {
        u32 n = L.outputs - o0 < L.chunk ? L.outputs - o0 : L.chunk;
        load(ECO_WBUF_AT, L.w + o0 * L.stride, n * L.stride);
        load(ECO_PBUF_AT, L.rq + 8 * o0, 8 * n);
        for (u32 r = 0; rows >> r; r++) {
            if (!(rows >> r & 1)) continue;
            u32 xr = x + r * L.step, extra = sums + (r == edge ? 4 * ECO_WIDTH : 0) + 4 * o0;
            for (u32 o = 0; o < n; o++) {
                u32 w = ECO_WBUF_AT + o * L.stride, rq = U32P(ECO_PBUF_AT)[2 * o + 1];
                s32 pre = S(rq >> ECO_RQ_PRE & ECO_RQ_PRE_MASK), a;
                if (L.wide && L.first) {
                    a = sum_split(S16P(w), S16P(xr), L.inputs, pre);
                } else {
                    a = L.first ? sum_features(S8P(w), S16P(xr), L.inputs)
                        : L.wide ? sum_wide(S16P(w), U8P(xr), L.inputs)
                                 : sum_hidden(S8P(w), U8P(xr), L.inputs);
                    if (sums) a += S32P(extra)[o];
                    a = rshift(a, pre);
                }
                s32 top = 1 << (rq >> ECO_RQ_SAT & ECO_RQ_SAT_MASK);
                a = clamp(a, -top, top) * S(rq & ECO_RQ_M_MASK) + S32P(ECO_PBUF_AT)[2 * o];
                a = rshift(a, S(rq >> ECO_RQ_SHIFT));
                u32 at = r * L.outputs + o0 + o;
                if (L.ends) S32P(out)[at] = clamp(a, -S(ECO_WIDE), S(ECO_WIDE));
                else U8P(out)[at] = (u8)clamp(a, 0, 255);
            }
        }
    }
}

/* A layer's sums over the shared part, into SUMS: over every tap, then without the tap `missing` (a column at the land's
   edge has no neighbour there, and reads 0 for it). */
static void shared_sums(u32 l, u32 missing) {
    struct eco_layer L;
    layer_of(l, &L);
    const u32 padded = (ECO_SHARED + 3) & ~3u;
    for (u32 o0 = 0; o0 < L.outputs; o0 += L.shared_chunk) {
        u32 n = L.outputs - o0 < L.shared_chunk ? L.outputs - o0 : L.shared_chunk;
        load(ECO_WBUF_AT, L.ws + o0 * L.shared_stride, n * L.shared_stride);
        for (u32 o = 0; o < n; o++) {
            s32 all = 0, edge = 0;
            for (u32 t = 0; t < L.taps; t++) {
                const s8 *w = S8P(ECO_WBUF_AT + o * L.shared_stride + t * padded);
                s32 a = sum_features(w, S16P(ECO_SHARED_AT), padded);
                all += a;
                if (t != missing) edge += a;
            }
            S32P(ECO_SUMS_AT)[o0 + o] = all;
            S32P(ECO_SUMS_AT)[ECO_WIDTH + o0 + o] = edge;
        }
    }
}

/* ------------------------------------------------------------------ the weather */

/* What every part shares, after the context's place, then what only the weather reads (tiles.ecointeger.common, pooled) */
static void weather_reads(struct pen *p) {
    const s32 water = GLOB(WATER);
    u32 day = eco_turn(ECO_DAY), year = eco_turn(ECO_YEAR);
    s32 cos_day = eco_sine(day + 16384), cos_year = eco_sine(year + 16384);
    s32 light = T1 / 2 - ((cos_day * S(ECO_DAY_SWING)) >> ECO_TQ);
    for (u32 k = 0; k < ECO_GLOBALS; k++) put(p, GLOB(k));
    ramp(p, GLOB(WARMTH) - S(ECO_FROST), ONE / 4);
    for (u32 k = 0; k < ECO_CLIMATE; k++) put(p, CLIMATE(k));
    put(p, eco_sine(day));
    put(p, eco_sine(year));
    put(p, cos_day);
    put(p, cos_year);
    put(p, clamp(light, 0, T1));
    ramp(p, light - T1 / 4, T1 / 20);
    ramp(p, light - S(ECO_DUSK), T1 / 20);
    onehot(p, WORLD(ECO_W_ACTION), ECO_ACTIONS);
    draws(p, 0, ECO_NOISE_GLOBAL);
    /* pooled */
    s32 low = lowest_ground(), room = low - water;
    s32 season = -((CLIMATE(ECO_C_SWING) * cos_year) >> ECO_TQ);
    put(p, low);
    put(p, room);
    ramp(p, room - S(ECO_LAKE_LOW), 4 * P1);
    ramp(p, S(ECO_LAKE_HIGH) - room, 4 * P1);
    put(p, (CLIMATE(ECO_C_RAIN) << (ECO_Q - ECO_TQ)) - GLOB(RAIN));
    put(p, (CLIMATE(ECO_C_WARMTH) << (ECO_Q - ECO_TQ)) - GLOB(WARMTH));
    put(p, season);
    put(p, (CLIMATE(ECO_C_RAIN) * season) >> ECO_TQ);
    put(p, (CLIMATE(ECO_C_STORMS) * ((2 * S(draw(0)) - ONE) >> (ECO_Q - ECO_TQ))) >> ECO_TQ);
    put(p, ((S(ECO_SEA) * CLIMATE(ECO_C_SEA)) << (ECO_PX - ECO_TQ)) - room);
}

static void stage_weather(void) {
    load(ECO_IN_SHIFT_AT, ECO_OFF_SHARED_IN, ECO_SHARED + ECO_POOLED);
    struct pen p = {S16P(ECO_SHARED_AT) + ECO_CONTEXT, S8P(ECO_IN_SHIFT_AT) + ECO_CONTEXT};
    weather_reads(&p);
    dense(ECO_L_GLOB0, 1, ECO_SHARED_AT + 2 * ECO_CONTEXT, ECO_GLOB0_AT, 0, NO_EDGE);
    dense(ECO_L_GLOB1, 1, ECO_GLOB0_AT, ECO_GLOB1_AT, 0, NO_EDGE);
    dense(ECO_L_GLOB2, 1, ECO_GLOB1_AT, ECO_WEATHER_AT, 0, NO_EDGE);
    struct pen context = {S16P(ECO_SHARED_AT), S8P(ECO_IN_SHIFT_AT)};
    for (u32 k = 0; k < ECO_CONTEXT; k++)
        put(&context, clamp(S32P(ECO_WEATHER_AT)[ECO_GLOBALS + k], -S(ECO_I16), S(ECO_I16)));
}

/* ------------------------------------------------------------------ the creatures sense */

/* the nearest to slot k among `who`, the first of equals, or NOBODY (tiles.ecointeger.nearest) */
static u32 nearest(u32 k, u32 who) {
    u32 best = NOBODY;
    s32 least = 0, x = SLOT(k, ECO_S_X);
    for (u32 j = 0; j < ECO_SLOTS; j++) {
        if (!(who >> j & 1)) continue;
        s32 d = size(SLOT(j, ECO_S_X) - x);
        if (best == NOBODY || d < least) best = j, least = d;
    }
    return best;
}

/* those who could eat slot k */
static u32 eaters(u32 k) {
    u32 out = 0;
    for (u32 j = 0; j < ECO_SLOTS; j++) out |= (u32)(EATS(j) >> k & 1) << j;
    return out;
}

/* What a hunter gains of the prey caught by it, their sizes summed: eaten * MEAL / size, which passes 32 bits, by MEAL's
   quotient and remainder; past what fills any hunter, a meal that does. */
static s32 meal(u32 eaten, s32 hunter) {
    u32 by = (u32)mx(hunter, S(ECO_LEAST_SIZE)), whole = ECO_MEAL / by;
    if (!eaten) return 0;
    if (whole >= 2u * ONE / eaten) return 2 * ONE;
    return S(eaten * whole + eaten * (ECO_MEAL % by) / by);
}

/* the slots' words for the step, who is there, and what a caught prey brings its hunter */
static void slots_open(void) {
    u32 there = 0, caught = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        struct eco_creature c;
        eco_creature(k, &c);
        SLOT(k, ECO_S_X) = c.x, SLOT(k, ECO_S_ENERGY) = c.energy, SLOT(k, ECO_S_WHO) = S(c.who);
        SLOT(k, ECO_S_MODE) = S(c.mode), SLOT(k, ECO_S_HEADING) = c.heading;
        there |= c.alive << k;
        caught |= (u32)(c.alive && c.mode == ECO_CAUGHT) << k;
    }
    THERE = there, ALIVE = there & ~caught, CAUGHT_BEFORE = caught;
    for (u32 i = 0; i < ECO_SLOTS; i++) {
        u32 who = (u32)SLOT(i, ECO_S_WHO), eats = 0;
        s32 large = S(ECO_PREDATOR) * TRAIT(who, ECO_TRAIT_SIZE);
        if (TRAIT(who, ECO_TRAIT_HUNTS) > T1 / 2)
            for (u32 j = 0; j < ECO_SLOTS; j++) {
                u32 other = (u32)SLOT(j, ECO_S_WHO);
                if (TRAIT(other, ECO_TRAIT_HUNTS) > T1 / 2 || TRAIT(other, ECO_TRAIT_FLIES) > T1 / 2) continue;
                if (S(ECO_PREY) * TRAIT(other, ECO_TRAIT_SIZE) + S(ECO_PREY_SLACK) < large) eats |= 1u << j;
            }
        EATS(i) = (u16)eats;
    }
    u32 eaten[ECO_SLOTS];
    for (u32 k = 0; k < ECO_SLOTS; k++) eaten[k] = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        if (!(caught >> k & 1)) continue;
        u32 by = nearest(k, eaters(k) & there);
        if (by != NOBODY) eaten[by] += (u32)TRAIT(SLOT(k, ECO_S_WHO), ECO_TRAIT_SIZE);
    }
    for (u32 k = 0; k < ECO_SLOTS; k++)
        SLOT(k, ECO_S_ENERGY) = mn(SLOT(k, ECO_S_ENERGY) + meal(eaten[k], TRAIT(SLOT(k, ECO_S_WHO), ECO_TRAIT_SIZE)), ONE);
}

/* the nearest of `who` to slot k: which side, how far, and how far against its sight */
static void found(struct pen *p, u32 k, u32 who, s32 sight) {
    static const u16 parts[3] = {2458, 2867, 4096}; /* 0.6, 0.7 and 1 of it, by 4096ths */
    u32 j = nearest(k, who);
    s32 gap = j == NOBODY ? 0 : SLOT(j, ECO_S_X) - SLOT(k, ECO_S_X), d = j == NOBODY ? 2 * S(ECO_W) * P1 : size(gap);
    put(p, j != NOBODY);
    put(p, (gap > 0) - (gap < 0));
    put(p, mn(d, S(ECO_W) * P1));
    for (u32 i = 0; i < 3; i++) ramp(p, d - (((sight >> 6) * S(parts[i])) >> 6), 20 * P1);
    ramp(p, d - 60 * P1, 20 * P1);
}

/* what slot k reads (tiles.ecointeger.sense); `preying`: hunters hungry enough to, `open`: those not in cover */
static void sense(struct pen *p, u32 k, u32 preying, u32 open) {
    const u32 there = THERE, alive = ALIVE, lives = alive >> k & 1, free = !(there >> k & 1);
    const u32 who = (u32)SLOT(k, ECO_S_WHO), mode = (u32)SLOT(k, ECO_S_MODE), others = lives ? alive : 0;
    const s32 x = SLOT(k, ECO_S_X), energy = SLOT(k, ECO_S_ENERGY), wide = S(ECO_W) * P1, cover = S(ECO_COVER) * P1;
    u32 kinds = 0, kin = 0, many = 0, at = column_at(x);
    for (u32 j = 0; j < ECO_SLOTS; j++) {
        if (!(alive >> j & 1)) continue;
        many++;
        kinds |= 1u << SLOT(j, ECO_S_WHO);
        if (j != k && SLOT(j, ECO_S_WHO) == S(who)) kin |= 1u << j;
    }
    put(p, S(lives));
    put(p, S(free));
    put(p, free && (~there & ((1u << k) - 1)));
    for (u32 s = 0; s < ECO_SPECIES; s++) put(p, !(kinds >> s & 1));
    for (u32 t = 0; t < ECO_TRAITS; t++) put(p, lives ? TRAIT(who, t) : 0);
    put(p, SLOT(k, ECO_S_HEADING));
    thermometer(p, lives ? energy : 0);
    onehot(p, lives ? mode : ECO_MODES, ECO_MODES);
    s32 growth = COLUMN(at, GROWTH);
    put(p, mn(growth, ONE / 10));
    fine(p, growth);
    put(p, S(eco_kind(at)));
    put(p, COLUMN(at, SNOW));
    put(p, x - S(at * ECO_COLUMN_PX));
    for (s32 off = -2; off <= 2; off++) under(p, GROUND(clamp(S(at) + off, 0, S(ECO_COLS) - 1)));
    ramp(p, x - 20 * P1, 20 * P1);
    ramp(p, wide - 20 * P1 - x, 20 * P1);
    ramp(p, x - cover, 20 * P1);
    ramp(p, wide - cover - x, 20 * P1);
    s32 sight = (TRAIT(who, ECO_TRAIT_SIGHT) * S(ECO_SIGHT)) << (ECO_PX - ECO_TQ);
    found(p, k, others & eaters(k) & preying, sight);
    found(p, k, others & EATS(k) & open, sight);
    found(p, k, others & kin, sight);
    draws(p, NOISE_SLOTS + ECO_NOISE_SLOT * k, ECO_NOISE_SLOT);
    ramp(p, 2 * S(many) - (2 * S(ECO_SLOTS - ECO_ROOM) - 1), 2);
}

static void stage_sense(void) {
    slots_open();
    in_shift(ECO_L_BODY0);
    u32 preying = 0, open = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        s32 x = SLOT(k, ECO_S_X);
        preying |= (u32)(SLOT(k, ECO_S_ENERGY) < S(ECO_PEACE)) << k;
        open |= (u32)(x >= S(ECO_COVER) * P1 && x <= S(ECO_W - ECO_COVER) * P1) << k;
    }
    const u32 step = eco_layers[ECO_L_BODY0].step;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        struct pen p = {S16P(ECO_BODY_IN_AT + k * step), S8P(ECO_IN_SHIFT_AT)};
        sense(&p, k, preying, open);
    }
    shared_sums(ECO_L_BODY0, 0);
    dense(ECO_L_BODY0, ALL, ECO_BODY_IN_AT, ECO_BODY0_AT, ECO_SUMS_AT, NO_EDGE);
}

static void stage_body(void) {
    dense(ECO_L_BODY1, ALL, ECO_BODY0_AT, ECO_BODY1_AT, 0, NO_EDGE);
    dense(ECO_L_BODY2, ALL, ECO_BODY1_AT, ECO_BODY_AT, 0, NO_EDGE);
}

/* ------------------------------------------------------------------ the step's third of the columns */

/* a column's own features (tiles.ecointeger.columns); `centre`: where a press sows */
static void column_reads(struct pen *p, u32 c, u32 mine, s32 centre) {
    onehot(p, eco_kind(c), ECO_KINDS);
    fine(p, eco_moist(c));
    fine(p, COLUMN(c, GROWTH));
    thermometer(p, COLUMN(c, GROWTH));
    fine(p, COLUMN(c, HEALTH));
    fine(p, COLUMN(c, SNOW));
    under(p, GROUND(c));
    draws(p, NOISE_COLUMNS + ECO_NOISE_COLUMN * c, ECO_NOISE_COLUMN);
    put(p, S(mine));
    put(p, 2 * S(c) - (S(ECO_COLS) - 1));
    ramp(p, S(ECO_SEED_REACH) - size(S(c << ECO_PX) - centre), P1);
}

/* The first layer for the third and a column each side: COL_IN holds the features of two each side, COL1 the outputs of
   one, so a row's three taps lie side by side in both. Past the land's ends features and outputs are 0. */
static void stage_col1(void) {
    const u32 from = eco_third_from(), n = eco_third_count(), own = eco_layers[ECO_L_COL1].own;
    s32 wind = (17 * GLOB(WIND)) >> (ECO_Q - ECO_PX), gust = (24 * (S(draw(5)) - ONE / 2)) >> (ECO_Q - ECO_PX);
    s32 centre = clamp(40 * P1 + wind + gust, 5 * P1, (S(ECO_COLS) - 6) * P1);
    in_shift(ECO_L_COL1);
    for (u32 r = 0; r < n + 4; r++) {
        struct pen p = {S16P(ECO_COL_IN_AT) + r * own, S8P(ECO_IN_SHIFT_AT)};
        s32 c = S(from + r) - 2;
        if (c >= 0 && c < S(ECO_COLS)) column_reads(&p, (u32)c, r >= 2 && r < n + 2, centre);
        else
            for (u32 k = 0; k < own; k++) p.at[k] = 0;
    }
    u32 rows = 0, edge = NO_EDGE, missing = 0;
    for (u32 r = 0; r < n + 2; r++) {
        u32 c = from + r - 1; /* -1 is past any column too */
        if (c < ECO_COLS) rows |= 1u << r;
        else
            for (u32 o = 0; o < ECO_WIDTH; o++) U8P(ECO_COL1_AT)[r * ECO_WIDTH + o] = 0;
        if (c == 0) edge = r, missing = 0;
        if (c == ECO_COLS - 1) edge = r, missing = 2;
    }
    shared_sums(ECO_L_COL1, missing);
    dense(ECO_L_COL1, rows, ECO_COL_IN_AT, ECO_COL1_AT, ECO_SUMS_AT, edge);
}

static u32 mine_rows(void) { return (1u << eco_third_count()) - 1; }

static void stage_col2(void) { dense(ECO_L_COL2, mine_rows(), ECO_COL1_AT, ECO_COL2_AT, 0, NO_EDGE); }

/* the columns' heads and their update; the next kind reads the plant's growth and health after the step's change */
static void stage_columns(void) {
    const u32 from = eco_third_from(), n = eco_third_count(), step = eco_layers[ECO_L_KIND0].step;
    dense(ECO_L_COL_OUT0, mine_rows(), ECO_COL2_AT, ECO_COL_OUT_AT, 0, NO_EDGE);
    in_shift(ECO_L_KIND0);
    for (u32 r = 0; r < n; r++) {
        u32 c = from + r;
        const s32 *d = S32P(ECO_COL_OUT_AT) + ECO_CHANGES * r;
        s32 growth = clamp(COLUMN(c, GROWTH) + d[ECO_CHANGE_GROWTH], 0, ONE);
        s32 health = clamp(COLUMN(c, HEALTH) + d[ECO_CHANGE_HEALTH], 0, ONE);
        struct pen p = {S16P(ECO_KIND_IN_AT + r * step), S8P(ECO_IN_SHIFT_AT)};
        for (u32 k = 0; k < ECO_WIDTH; k++) put(&p, U8P(ECO_COL2_AT)[r * ECO_WIDTH + k]);
        put(&p, clamp(growth, 0, ONE >> 4));
        put(&p, clamp(growth, 0, ONE >> 8));
        ramp(&p, growth - S(ECO_ROOT), S(ECO_ROOT_RAMP));
        fine(&p, health);
        under(&p, GROUND(c));
    }
    dense(ECO_L_KIND0, mine_rows(), ECO_KIND_IN_AT, ECO_KIND0_AT, 0, NO_EDGE);
    dense(ECO_L_KIND1, mine_rows(), ECO_KIND0_AT, ECO_KIND1_AT, 0, NO_EDGE);
    const s32 sprout = WORLD(ECO_W_ACTION) == ECO_ACTION_SEED ? S(ECO_SEEDLING) : S(ECO_SPROUT);
    for (u32 r = 0; r < n; r++) {
        u32 c = from + r, old = eco_kind(c);
        const s32 *d = S32P(ECO_COL_OUT_AT) + ECO_CHANGES * r;
        u32 kind = choose(S32P(ECO_KIND1_AT) + ECO_KINDS * r, ECO_KINDS, old, S(ECO_RARE), decision(ECO_DECISIONS * ECO_SLOTS + c));
        s32 growth = clamp(COLUMN(c, GROWTH) + d[ECO_CHANGE_GROWTH], 0, ONE);
        s32 health = clamp(COLUMN(c, HEALTH) + d[ECO_CHANGE_HEALTH], 0, ONE);
        COLUMN(c, MOIST_KIND) = clamp(eco_moist(c) + d[ECO_CHANGE_MOIST], 0, ONE) | S(kind << ECO_KIND_SHIFT);
        COLUMN(c, GROWTH) = !kind ? 0 : old ? growth : sprout;
        COLUMN(c, HEALTH) = !kind ? 0 : old ? health : ONE;
        COLUMN(c, SNOW) = clamp(COLUMN(c, SNOW) + d[ECO_CHANGE_SNOW], 0, ONE);
    }
}

/* ------------------------------------------------------------------ the creatures act */

/* spend * hunger / 2**12, rounded: the product passes 32 bits, so spend's whole and part are multiplied apart; the whole is
   held where even the least hunger empties or fills any creature */
static s32 spent(s32 spend, s32 hunger) {
    s32 whole = clamp(spend >> 12, -16384, 16384), part = spend & 4095;
    return whole * hunger + rshift(part * hunger, 12);
}

/* What each does: its mode, heading and move, a bite of the plant where it now is, what it spends. A free or caught slot
   does nothing, so its network is not run. */
static void stage_act(void) {
    const u32 alive = ALIVE;
    dense(ECO_L_DO0, alive, ECO_BODY_AT, ECO_DO0_AT, 0, NO_EDGE);
    dense(ECO_L_DO1, alive, ECO_DO0_AT, ECO_DO1_AT, 0, NO_EDGE);
    s32 bites[ECO_SLOTS];
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        if (!(alive >> k & 1)) continue;
        const s32 *d = S32P(ECO_DO1_AT) + ECO_DOES * k;
        u32 mode = choose(d + ECO_DO_MODE, ECO_MODES, 0, 0, decision(ECO_DECISIONS * k));
        u32 left = choose(d + ECO_DO_TURN, 2, 0, 0, decision(ECO_DECISIONS * k + 1));
        s32 x = clamp(SLOT(k, ECO_S_X) + d[ECO_DO_MOVE], -S(ECO_FAR_X), 2 * S(ECO_FAR_X)), there = mx(COLUMN(column_at(x), GROWTH) - S(ECO_STUB), 0);
        s32 hunger = (S(ECO_HUNGER) * (S(ECO_HUNGER_LEAST) + TRAIT(SLOT(k, ECO_S_WHO), ECO_TRAIT_HUNGER))) >> ECO_TQ;
        bites[k] = mode == ECO_GRAZE ? mn(clamp(d[ECO_DO_BITE], 0, S(ECO_BITE)), there) : 0;
        SLOT(k, ECO_S_MODE) = S(mode), SLOT(k, ECO_S_HEADING) = left ? -1 : 1, SLOT(k, ECO_S_X) = x;
        SLOT(k, ECO_S_ENERGY) = clamp(SLOT(k, ECO_S_ENERGY) + spent(d[ECO_DO_SPEND], hunger) + ((bites[k] * S(ECO_FEEDS)) >> ECO_FEEDS_SHIFT), 0, ONE);
    }
    /* the bites leave the plants once all are taken: two on one plant each saw it whole */
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        if (!(alive >> k & 1)) continue;
        u32 c = column_at(SLOT(k, ECO_S_X));
        COLUMN(c, GROWTH) = mx(COLUMN(c, GROWTH) - bites[k], 0);
    }
}

/* ------------------------------------------------------------------ what becomes of them */

/* what decides slot k's fate (tiles.ecointeger.fate_reads), after its body's activations */
static void fate_reads(struct pen *p, u32 k, u32 hunting) {
    s32 x = SLOT(k, ECO_S_X);
    u32 j = nearest(k, eaters(k) & hunting);
    s32 d = (j == NOBODY ? 2 * S(ECO_W) * P1 : size(SLOT(j, ECO_S_X) - x)) - S(ECO_CATCH);
    for (u32 i = 0; i < ECO_WIDTH; i++) put(p, U8P(ECO_BODY_AT)[k * ECO_WIDTH + i]);
    thermometer(p, SLOT(k, ECO_S_ENERGY));
    put(p, j != NOBODY);
    ramp(p, d, 2 * P1);
    ramp(p, d, 10 * P1);
    ramp(p, x + 60 * P1, 10 * P1);
    ramp(p, (S(ECO_W) + 60) * P1 - x, 10 * P1);
    draws(p, NOISE_SLOTS + ECO_NOISE_SLOT * k, ECO_NOISE_SLOT);
}

static u32 lowest_bit(u32 v) {
    u32 k = 0;
    while (!(v >> k & 1)) k++;
    return k;
}

static u32 count(u32 v) {
    u32 n = 0;
    for (; v; v &= v - 1) n++;
    return n;
}

/* Caught, gone or a parent, for those that live; an arrival, for the slots free when the step began; then the slots. */
static void creatures_update(void) {
    const u32 alive = ALIVE;
    u32 caught = 0, gone = 0, parents = 0, fresh = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        if (!(alive >> k & 1)) continue;
        const s32 *f = S32P(ECO_FATE2_AT) + ECO_FATES * k;
        const u32 first = ECO_DECISIONS * k + 2;
        caught |= choose(f + ECO_FATE_CAUGHT, 2, 0, S(ECO_RARE), decision(first)) << k;
        gone |= choose(f + ECO_FATE_GONE, 2, 0, S(ECO_RARE), decision(first + 1)) << k;
        parents |= choose(f + ECO_FATE_PARENT, 2, 0, S(ECO_RARE), decision(first + 2)) << k;
    }
    u32 lives = alive & ~(gone & ~caught), free = ALL & ~lives & ~CAUGHT_BEFORE;
    parents &= lives & ~caught;
    for (u32 k = 0; k < ECO_SLOTS; k++)
        if (caught >> k & 1) SLOT(k, ECO_S_MODE) = ECO_CAUGHT;
    /* the first parent's young, into the first free slot */
    if (parents && count(free) > ECO_ROOM) {
        u32 a = lowest_bit(parents), f = lowest_bit(free);
        SLOT(f, ECO_S_X) = SLOT(a, ECO_S_X), SLOT(f, ECO_S_WHO) = SLOT(a, ECO_S_WHO);
        SLOT(f, ECO_S_HEADING) = -SLOT(a, ECO_S_HEADING);
        SLOT(a, ECO_S_ENERGY) -= S(ECO_BIRTH_COSTS);
        SLOT(f, ECO_S_ENERGY) = S(ECO_BORN_WITH);
        fresh |= 1u << f;
    }
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        if ((THERE | fresh) >> k & 1) continue;
        const s32 *z = S32P(ECO_COME1_AT) + ECO_COMES * k, *to = z + ECO_COME_SIDE;
        u32 comes = choose(z + ECO_COME_WHO, 1 + ECO_SPECIES, 0, S(ECO_RARE), decision(ECO_DECISIONS * k + 5));
        if (!comes) continue;
        s32 side = to[1] > to[0] ? -1 : 1, half = S(ECO_W) / 2, inset = comes - 1 == ECO_FLYER ? -10 : S(ECO_COVER);
        SLOT(k, ECO_S_X) = (half - side * (half - inset)) * P1;
        SLOT(k, ECO_S_WHO) = S(comes) - 1, SLOT(k, ECO_S_HEADING) = side, SLOT(k, ECO_S_ENERGY) = S(ECO_COMES_WITH);
        fresh |= 1u << k;
    }
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        struct eco_creature c;
        eco_creature(k, &c); /* its age is still the state's */
        u32 new = fresh >> k & 1;
        c.alive = (lives | fresh) >> k & 1;
        c.x = SLOT(k, ECO_S_X), c.energy = SLOT(k, ECO_S_ENERGY), c.heading = SLOT(k, ECO_S_HEADING);
        c.who = (u32)SLOT(k, ECO_S_WHO);
        c.mode = new ? ECO_GRAZE : (u32)SLOT(k, ECO_S_MODE);
        c.age = new ? 0 : c.age + 1;
        creature_put(k, &c);
    }
}

static void weather_update(void) {
    const s32 *d = S32P(ECO_WEATHER_AT), low = lowest_ground();
    GLOB(RAIN) = clamp(GLOB(RAIN) + d[RAIN], 0, ONE);
    GLOB(WIND) = clamp(GLOB(WIND) + d[WIND], -2 * ONE, 2 * ONE);
    GLOB(WARMTH) = clamp(GLOB(WARMTH) + d[WARMTH], 0, ONE);
    GLOB(WATER) = clamp(GLOB(WATER) + d[WATER], low - S(ECO_LAKE_HIGH), low - S(ECO_LAKE_LOW));
}

static void stage_fate(void) {
    const u32 alive = ALIVE, step = eco_layers[ECO_L_FATE0].step;
    u32 hunting = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) hunting |= (u32)(SLOT(k, ECO_S_MODE) == S(ECO_HUNT)) << k;
    hunting &= alive;
    in_shift(ECO_L_FATE0);
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        struct pen p = {S16P(ECO_FATE_IN_AT + k * step), S8P(ECO_IN_SHIFT_AT)};
        if (alive >> k & 1) fate_reads(&p, k, hunting);
    }
    dense(ECO_L_FATE0, alive, ECO_FATE_IN_AT, ECO_FATE0_AT, 0, NO_EDGE);
    dense(ECO_L_FATE1, alive, ECO_FATE0_AT, ECO_FATE1_AT, 0, NO_EDGE);
    dense(ECO_L_FATE2, alive, ECO_FATE1_AT, ECO_FATE2_AT, 0, NO_EDGE);
    dense(ECO_L_COME0, ALL & ~THERE, ECO_BODY_AT, ECO_COME0_AT, 0, NO_EDGE);
    dense(ECO_L_COME1, ALL & ~THERE, ECO_COME0_AT, ECO_COME1_AT, 0, NO_EDGE);
    creatures_update();
    weather_update();
}

/* ------------------------------------------------------------------ a new world (tiles.ecostart) */

/* start draw i of a seed: the world's own hash under a salted seed, ECO_NOISE draws a step (tiles.ecostart.draws) */
static u32 start_draw(u32 seed, u32 i) { return draw24(seed ^ ECO_START_SALT, i / ECO_NOISE, i % ECO_NOISE); }

u32 eco_next_seed(u32 ms) { return draw24(WORLD(ECO_W_SEED) ^ ECO_START_SALT, ms, 0); }

/* The ground: octaves of points a normal draw high (the sum of ECO_START_SUM even ones), a line between them, each octave
   twice as fine and half as high; summed over ECO_W - 1, then divided once, above 0. */
static void start_ground(u32 seed) {
    u32 i = ECO_START_GROUND;
    for (u32 c = 0; c < ECO_COLS; c++) GROUND(c) = 0;
    for (u32 o = 0; o < ECO_START_OCTAVES; o++) {
        const u32 spans = ECO_START_SPANS << o;
        s32 point[(ECO_START_SPANS << (ECO_START_OCTAVES - 1)) + 1];
        for (u32 p = 0; p <= spans; p++) {
            u32 sum = 0;
            for (u32 k = 0; k < ECO_START_SUM; k++) sum += start_draw(seed, i++);
            point[p] = (S(sum) - S(ECO_START_SUM / 2) * ONE) >> (ECO_Q - ECO_START_Q);
        }
        for (u32 c = 0; c < ECO_COLS; c++) {
            u32 at = spans * (c * ECO_COLUMN_W + ECO_COLUMN_W / 2), p = at / (ECO_W - 1);
            s32 line = point[p] * S(ECO_W - 1) + (point[p + 1] - point[p]) * S(at % (ECO_W - 1));
            GROUND(c) += line * S(1u << (ECO_START_OCTAVES - 1 - o));
        }
    }
    for (u32 c = 0; c < ECO_COLS; c++) {
        s32 height = S((u32)(GROUND(c) + S(ECO_START_ABOVE * (ECO_W - 1))) / (ECO_W - 1)) - S(ECO_START_ABOVE);
        GROUND(c) = S(ECO_START_LEVEL) + height * S(ECO_START_RISE);
    }
}

static void start_columns(u32 seed) {
    const s32 share = ECO_Q - ECO_TQ, wet = CLIMATE(ECO_C_RAIN) << share, cover = CLIMATE(ECO_C_COVER) << share;
    for (u32 c = 0; c < ECO_COLS; c++) {
        const u32 i = ECO_START_COLUMN + 3 * c, u = start_draw(seed, i + 1);
        u32 sown = S(start_draw(seed, i)) < cover && GROUND(c) <= GLOB(WATER) + P1; /* nothing under the lake */
        u32 kind = 1 + (u >= ECO_START_KIND2) + (u >= ECO_START_KIND3) + (u >= ECO_START_KIND4);
        s32 growth = S(ECO_START_GROWN) + ((S(start_draw(seed, i + 2) >> (ECO_Q - ECO_TQ)) * S(ECO_START_MORE)) >> (2 * ECO_TQ - ECO_Q));
        COLUMN(c, MOIST_KIND) = wet | S((sown ? kind : 0) << ECO_KIND_SHIFT);
        COLUMN(c, GROWTH) = sown ? growth : 0;
        COLUMN(c, HEALTH) = sown ? ONE : 0;
        COLUMN(c, SNOW) = 0;
    }
}

static void start_creatures(u32 seed) {
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        const u32 i = ECO_START_CREATURE + 2 * k;
        struct eco_creature c;
        c.alive = k < ECO_STARTERS;
        c.who = c.alive ? eco_starters[k] : 0;
        c.mode = ECO_GRAZE, c.age = 0;
        c.x = S(ECO_COVER) * P1 + S(start_draw(seed, i) >> (ECO_Q - ECO_PX)) * S(ECO_W - 2 * ECO_COVER);
        c.energy = S(ECO_START_ENERGY);
        c.heading = start_draw(seed, i + 1) >> (ECO_Q - 1) ? 1 : -1;
        creature_put(k, &c);
    }
}

void eco_new(u32 land, u32 seed) {
    WORLD(ECO_W_MAGIC) = ECO_MAGIC;
    WORLD(ECO_W_T) = start_draw(seed, 0) % ECO_YEAR;
    WORLD(ECO_W_SEED) = seed;
    WORLD(ECO_W_ACTION) = 0;
    WORLD(ECO_W_LAND) = land;
    WORLD(ECO_W_STEPS) = 0;
    WORLD(ECO_W_STAGE) = 0;
    load(ECO_CLIMATE_AT, ECO_OFF_LANDS + 4 * ECO_BIOME_WORDS * land, 4 * ECO_BIOME_WORDS);
    start_ground(seed);
    GLOB(RAIN) = CLIMATE(ECO_C_RAIN) << (ECO_Q - ECO_TQ);
    GLOB(WIND) = 0;
    GLOB(WARMTH) = CLIMATE(ECO_C_WARMTH) << (ECO_Q - ECO_TQ);
    GLOB(WATER) = lowest_ground() - S(ECO_LAKE_REST) - ((S(ECO_SEA) * CLIMATE(ECO_C_SEA)) << (ECO_PX - ECO_TQ));
    start_columns(seed);
    start_creatures(seed);
}

void eco_start(u32 land) { eco_new(land, ECO_SEED); }

/* ------------------------------------------------------------------ the step */

u32 eco_stage(u32 stage) {
    switch (stage) {
    case ECO_STAGE_WEATHER: stage_weather(); return 0;
    case ECO_STAGE_SENSE: stage_sense(); return 0;
    case ECO_STAGE_BODY: stage_body(); return 0;
    case ECO_STAGE_COL1: stage_col1(); return 0;
    case ECO_STAGE_COL2: stage_col2(); return 0;
    case ECO_STAGE_COLUMNS: stage_columns(); return 0;
    case ECO_STAGE_ACT: stage_act(); return 0;
    default: stage_fate(); break;
    }
    WORLD(ECO_W_T)++;
    WORLD(ECO_W_STEPS)++;
    return 1;
}

u32 eco_hash(void) {
    u32 h = 2166136261u;
    for (u32 k = 0; k < ECO_STATE_WORDS; k++) {
        h ^= U32P(ECO_GLOB_AT)[k];
        h *= 16777619u;
    }
    return h;
}
