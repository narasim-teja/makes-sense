/* How the worlds' animals move on the picture: tiles.gait in C (the Python is the reference; tests/test_chip_worlds.py holds them
   equal). A walker a slot follows its creature step by step; a frame shows it part of the way through its last step. */
#include "worlds.h"

#define U ((s32)GAIT_U)
#define G(n) ((s32)(GAIT_##n))

/* what the picture reads of a creature: x in 16ths of a px, the rest in one word (GCC reads neighbouring bytes tested together as
   one, in the wrong byte order: aeon.gcc) */
struct beast { s32 x; volatile u32 is; };
enum { ALIVE = 1, LEFT = 2, SATED = 4, FRESH = 8, ENTERS = 16, WHO = 8, MODE = 16 };
#define IS(b, what) (((b)->is & (what)) != 0)
#define WHO_OF(b) ((b)->is >> WHO & 0xFF)
#define MODE_OF(b) ((b)->is >> MODE & 0xFF)

static s32 size(s32 a) { return a < 0 ? -a : a; }
static s32 least(s32 a, s32 b) { return a < b ? a : b; }
static s32 most(s32 a, s32 b) { return a > b ? a : b; }
/* division that floors, and what is left of it, for m > 0 */
static s32 whole(s32 a, s32 m) {
    s32 q = a / m;
    return q * m > a ? q - 1 : q;
}
static s32 left_of(s32 a, s32 m) { return a - whole(a, m) * m; }

u32 skin_byte(u32 skin, u32 k) { return world_skins[WORLD_SKIN_WORDS * skin + (k >> 2)] >> 8 * (k & 3) & 0xFF; }
u32 skin_of(u32 who) { return (u32)art[WORLD_A_SKINS + who]; }

static void beast_of(u32 k, struct beast *b) {
    struct eco_creature c;
    eco_creature(k, &c);
    b->x = c.x >> (WS(STATE_PX) - 4);
    b->is = c.who << WHO | c.mode << MODE;
    if (c.alive) b->is |= ALIVE;
    if (c.heading < 0) b->is |= LEFT;
    if (c.energy > WS(SATED)) b->is |= SATED;
    if (!c.alive || c.age) return;
    b->is |= FRESH;
    if (c.who != WORLD_FLYER && (c.x == WS(EDGE_LEFT) || c.x == WS(EDGE_RIGHT))) b->is |= ENTERS;
}

#define HOW(left, run, act, count) ((u32)(left) | (u32)(run) << 1 | (u32)(act) << 2 | (u32)(count) << 5)
/* A call of its own: its numbers come whole in registers (worlds.h: held). */
static __attribute__((noinline)) void put(struct walker *w, s32 x, s32 v, u32 depth, u32 how) {
    w->x = (s16)x, w->v = (s16)v, w->depth = (u8)depth, w->how = (u8)how;
}

static s32 off(u32 k) { return 5 * (s32)k; }

/* the place slot k may stop at nearest to x */
static s32 station(u32 k, s32 x, s32 stops) {
    s32 s = stops * U;
    return whole(x + off(k) * U + s / 2, s) * s - off(k) * U;
}

static void begin(u32 k, const struct beast *b, u32 skin, struct walker *w) {
    if (!IS(b, ALIVE)) put(w, 0, 0, 0, HOW(0, 0, GAIT_GONE, 0));
    else if (WHO_OF(b) == WORLD_FLYER) put(w, b->x, 0, 0, HOW(IS(b, LEFT), 0, GAIT_STAND, 0));
    else {
        s32 x = b->x + (IS(b, ENTERS) ? (IS(b, LEFT) ? G(ENTERS) * U : -G(ENTERS) * U) : 0);
        put(w, station(k, x, (s32)skin_byte(skin, WORLD_SKIN_STOPS)), 0, (u32)landscape_lanes[k % LANDSCAPE_NLANES], HOW(IS(b, LEFT), 0, GAIT_STAND, 0));
    }
}

/* what a creature's state would have it do where it stands */
static u32 means(const struct beast *b) {
    if (MODE_OF(b) == WORLD_REST || (WHO_OF(b) == WORLD_HUNTER && MODE_OF(b) == WORLD_GRAZE && IS(b, SATED))) return GAIT_LIE;
    if (MODE_OF(b) == WORLD_HUNT) return GAIT_CROUCH;
    return MODE_OF(b) == WORLD_GRAZE && WHO_OF(b) != WORLD_HUNTER ? GAIT_EAT : GAIT_STAND;
}

/* the slot nearest to k's creature: a hunter that hunts, or any it may hunt; ECO_SLOTS: none */
static u32 nearest(const struct beast *bs, u32 k, int hunters) {
    u32 best = ECO_SLOTS;
    s32 at = 0;
    for (u32 j = 0; j < ECO_SLOTS; j++) {
        const struct beast *b = &bs[j];
        if (j == k || !IS(b, ALIVE)) continue;
        if (hunters ? WHO_OF(b) != WORLD_HUNTER || MODE_OF(b) != WORLD_HUNT : WHO_OF(b) != WORLD_SMALL && WHO_OF(b) != WORLD_LARGE) continue;
        s32 d = size(b->x - bs[k].x);
        if (best == ECO_SLOTS || d < at) best = j, at = d;
    }
    return best;
}

static void follow(u32 k, const struct beast *bs, const struct walker *cast, struct walker *out) {
    const struct walker *w = &cast[k];
    const struct beast *b = &bs[k];
    u32 act = WALKER_ACT(w), count = WALKER_COUNT(w), left = WALKER_LEFT(w), run = WALKER_RUNS(w), skin = skin_of(WHO_OF(b));
    if (act == GAIT_PUFF && count > 1) {
        put(out, w->x, w->v, w->depth, HOW(left, run, act, count - 1));
        return;
    }
    if (!IS(b, ALIVE) || act >= GAIT_PUFF || IS(b, FRESH) || size(b->x - w->x) > G(FAR)) {
        begin(k, b, skin, out);
        return;
    }
    if (WHO_OF(b) == WORLD_FLYER) {
        put(out, b->x, b->x - w->x, 0, HOW(IS(b, LEFT), 0, GAIT_STAND, 0));
        return;
    }
    if (act == GAIT_STRIKE) {
        put(out, w->x, 0, w->depth, HOW(left, run, count > 1 ? GAIT_STRIKE : IS(b, SATED) ? GAIT_LIE : GAIT_STAND, count ? count - 1 : 0));
        return;
    }
    const s32 stops = (s32)skin_byte(skin, WORLD_SKIN_STOPS), pace = (s32)skin_byte(skin, WORLD_SKIN_PACE);
    const s32 gap = b->x - w->x, speed = size(w->v);
    const int hunts = MODE_OF(b) == WORLD_HUNT, hurried = hunts || MODE_OF(b) == WORLD_FLEE;
    if (w->v == 0) {
        u32 meant = means(b);
        count = meant != act ? count + 1 : 0;
        s32 lag = act == GAIT_LIE ? G(CONTENT_LAG) : hurried ? G(HURRY_LAG) : (s32)skin_byte(skin, WORLD_SKIN_LAG);
        if (size(gap) < lag * U) {
            if (count >= GAIT_SURE) put(out, w->x, 0, w->depth, HOW(left, run, meant, 0));
            else put(out, w->x, 0, w->depth, HOW(left, run, act, count));
            return;
        }
        left = gap < 0, count = 0, run = 0;
    }
    const s32 side = left ? -1 : 1, ahead = gap * side;
    count = hurried ? (u32)least((s32)count + 1, G(STALKS)) : 0;
    const int sure = count >= (hunts ? GAIT_STALKS : GAIT_SURE);
    const s32 slow = hurried ? G(NUDGE) : pace * U;
    const s32 want = most(speed - G(EASE), least(speed + G(EASE), most(slow, least(ahead >> 1, G(MOST)))));
    /* to the place to stop nearest to its creature, or to the next one ahead that it can stop at gently */
    const s32 far = speed <= most(pace * U, G(EASE)) ? 0 : speed - G(EASE);
    s32 to_go = (station(k, b->x, stops) - w->x) * side;
    if (to_go < far) {
        to_go = left_of(-((w->x + off(k) * U) * side), stops * U);
        if (to_go < far) to_go += stops * U;
    }
    const s32 v = least(want, to_go);
    if (v == 0) {
        put(out, w->x, 0, w->depth, HOW(left, 0, GAIT_STAND, 0));
        return;
    }
    u32 runs = sure || v > pace * U + U + U / 2 || (run && v > pace * U);
    const s32 now = left_of(((w->x >> 4) + off(k)) * side, G(FRAME_PX) * (s32)skin_byte(skin, WORLD_SKIN_FRAMES));
    if (!((run ? GAIT_TO_WALK : GAIT_TO_RUN) >> now & 1)) runs = run;
    u32 depth = w->depth;
    if (hunts) {
        u32 prey = nearest(bs, k, 0);
        if (prey != ECO_SLOTS && WALKER_ACT(&cast[prey]) < GAIT_PUFF) {
            u32 its = cast[prey].depth;
            depth = its > depth ? depth + 1 : its < depth ? depth - 1 : depth;
        }
    }
    put(out, w->x + v * side, v * side, depth, HOW(left, runs, hunts && count >= GAIT_SURE ? GAIT_CROUCH : GAIT_STAND, count));
}

void gait_forget(void) {
    for (u32 k = 0; k < ECO_SLOTS; k++) put(&WALKERS[k], 0, 0, 0, HOW(0, 0, GAIT_GONE, 0));
}

void gait_step(void) {
    struct beast bs[ECO_SLOTS];
    struct walker cast[ECO_SLOTS]; /* as they were */
    u32 struck = 0;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        const struct walker *w = &WALKERS[k];
        cast[k].x = w->x, cast[k].v = w->v, cast[k].depth = w->depth, cast[k].how = w->how;
        beast_of(k, &bs[k]);
    }
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        const struct walker *w = &cast[k];
        if (!IS(&bs[k], ALIVE) || MODE_OF(&bs[k]) != WORLD_CAUGHT || WALKER_ACT(w) >= GAIT_PUFF) continue;
        put(&WALKERS[k], w->x, 0, w->depth, HOW(WALKER_LEFT(w), WALKER_RUNS(w), GAIT_PUFF, GAIT_PUFFS));
        u32 h = nearest(bs, k, 1);
        if (h != ECO_SLOTS && WALKER_ACT(&cast[h]) < GAIT_PUFF) {
            u32 beyond = cast[h].x > w->x;
            s32 to = w->x + (beyond ? 6 * U : -6 * U);
            put(&WALKERS[h], to, to - cast[h].x, w->depth, HOW(beyond, 0, GAIT_STRIKE, GAIT_STRIKES));
            struck |= 1u << h;
        }
        struck |= 1u << k;
    }
    for (u32 k = 0; k < ECO_SLOTS; k++)
        if (!(struck >> k & 1)) follow(k, bs, cast, &WALKERS[k]);
}

/* ---- what is seen of it */

s32 gait_px(const struct walker *w, s32 phase) { return (w->x - w->v + ((w->v * phase) >> 8)) >> 4; }

/* frame n of a skin's gait: 0 walk, 1 run, 2 stalk */
static u32 moment(u32 skin, u32 gait, u32 n) {
    u32 at = WORLD_SKIN_BYTES + 2 * (WORLD_STRIDE * gait + n);
    return world_skins[WORLD_SKIN_WORDS * skin + (at >> 2)] >> 8 * (at & 2) & 0xFFFF;
}

/* the px of its way it has come, from where its gait begins */
static s32 stride(u32 k, const struct walker *w, s32 phase) {
    s32 come = gait_px(w, phase) + off(k);
    return WALKER_LEFT(w) ? -come : come;
}

u32 gait_frame(u32 k, const struct walker *w, u32 skin, s32 phase, u32 t) {
    u32 act = WALKER_ACT(w);
    if (act == GAIT_STRIKE) return skin_byte(skin, WORLD_SKIN_LEAP) | (w->v ? (u32)landscape_hop[phase >> 5 & 7] << 8 : 0);
    if (w->v) {
        u32 gait = WALKER_RUNS(w) ? 1 : act == GAIT_CROUCH ? 2 : 0;
        return moment(skin, gait, (u32)left_of(whole(stride(k, w, phase), G(FRAME_PX)), (s32)skin_byte(skin, WORLD_SKIN_FRAMES + gait)));
    }
    if (act == GAIT_EAT) {
        u32 beat = (t + 5 * k) % GAIT_LOOKS;
        return skin_byte(skin, beat < GAIT_CHEWS ? WORLD_SKIN_EATS + (beat & 1) : WORLD_SKIN_STANDS);
    }
    return skin_byte(skin, act == GAIT_LIE ? WORLD_SKIN_LIES : act == GAIT_CROUCH ? WORLD_SKIN_CROUCHES : WORLD_SKIN_STANDS);
}

u32 gait_wings(u32 k, const struct walker *w, u32 skin, s32 phase) {
    s32 way = stride(k, w, phase), n = (s32)skin_byte(skin, WORLD_SKIN_FRAMES);
    if (left_of(whole(way, G(FRAME_PX) * n), G(GLIDES)) >= G(BEATS)) return moment(skin, 0, 1);
    return moment(skin, 0, (u32)left_of(whole(way, G(FRAME_PX)), n));
}
