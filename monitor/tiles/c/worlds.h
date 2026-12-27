/* What the files that draw the model's worlds share (worlds.c, worlds_back.c, worlds_front.c): a frame's view, the world's row of
   numbers and its tables in RAM, the cell being drawn. tiles.worlds is the rule, tiles.atlas the worlds, tiles.chip.tables the
   tables; nothing here or in those files asks which world it is.

   The CPU has no data cache: a word from flash takes ~166 cycles, a byte or a half ~426. So flash is read by
   words, and what a pixel needs is in RAM before its loop begins.

   Where the C keeps only a part of a word or a half (a cast to u8, a mask, a shift by 8 or 16), GCC loads that part alone, from
   its big-endian place, and the AEON gets another part of it. It does not do so to a volatile: so the tables, a world's row and
   the numbers below that are cut are volatile. No warning tells; tests/test_worlds_chip.py finds a read it missed. */
#pragma once
#include "eco_net.h"
#include "picture.h"

/* chip.h's constants are unsigned: every one that meets a signed number goes through a macro that casts it */
#define WS(n) ((s32)(WORLD_##n))
#define WI(n) WORLD_I_##n
/* a number brought whole to a register before a part of it is kept: GCC would read that part alone from where it had put the
   number by on the stack, from the wrong end of it (aeon.gcc.split_spills refuses a program where it did) */
static inline s32 held(s32 x) {
    __asm__("" : "+r"(x));
    return x;
}
#define WHOLE(word) (*(const volatile s32 *)&(word)) /* a word of the state, before a part of it is taken */

/* ---- a world's row (tiles.chip.tables.art): halves, two a word in flash; its first WORLD_HOT in RAM since the world began */
#define art ((volatile s16 *)GRAM(ECO_ROW_AT))
#define ART(n) art[WORLD_A_##n]
#define COUNT_OF(n) art[WORLD_A_##n - 1]
#define ART_LIST(n, k) (art + WORLD_A_##n + WS(SIZE_##n) * (k))
s32 art_cold(u32 land, u32 k); /* number k of a world's row, from flash (worlds_tables.c) */

/* ---- tables made once a land, beside the model's RAM (tiles.chip.tables.AREAS) */
#define GROUND_PX ((u8 *)GRAM(ECO_GROUND_PX_AT)) /* the ground line under each px */
#define CREST ((u8 *)GRAM(ECO_CREST_AT))         /* the massif's top row over it */
#define HAZED ((u8 *)GRAM(ECO_HAZED_AT))         /* the haze's offset */
#define TURF ((u8 *)GRAM(ECO_TURF_AT))           /* by texture px: 0 grass, 1 lit, 2 dark (bits 1:0); how dry it is (3:2) */
#define GRAIN ((u8 *)GRAM(ECO_GRAIN_AT))         /* by texture px: the noise that breaks the snow's edge */
#define SINE ((s16 *)GRAM(ECO_SINE_AT))          /* tiles.landscape.SIN256's first quarter, at 2**8 */
static inline s32 sin256(u32 k) {
    u32 q = k >> 6 & 3, r = k & 63;
    s32 v = SINE[q & 1 ? 64 - r : r];
    return q & 2 ? -v : v;
}
#define SIN256(k) sin256(k)

/* one thing that moves: a pose's rows (tiles.skins, world_pose_rows from `first`) at (x0, y0) in a lane */
struct landscape_sprite { s16 x0, y0; u16 first; u8 rows, wide, lane, flip, inks; };
/* a cloud: its puffs and their box, over row `floor` */
struct world_cloud { s16 left, right, top, bottom, floor, rx[WORLD_PUFFS], ry[WORLD_PUFFS]; u8 rad[WORLD_PUFFS], there; };
/* a column's plant that stands, made once a step */
struct world_plant { s16 base; u8 c, h, look, reach; };
#define PLANTS ((struct world_plant *)GRAM(ECO_PLANTS_AT))
enum { LOOK_KIND = 3, LOOK_LANE = 2, LOOK_WILTS = 1 << 4, LOOK_SNOWY = 1 << 5, LOOK_GROWN = 1 << 6, LOOK_OTHER = 1 << 7 };
/* look: its kind less 1 (bits 1:0) and lane (3:2); in bloom or in berries; the flower's other colour, or a shape unflipped */

/* what a frame is drawn from (tiles.worlds.View) */
struct landscape_view {
    volatile u32 seed, land, t, frame, year;
    const u16 *sprouted;
    volatile s32 rain, wind, warmth, phase;
    s16 sx, sy, sr, light, water, sun2, glow1, glow2, moon2, density, lean;
    u8 moon, up, stars, white, snow, nsprites, nplants, clear; /* clear: tiles.worlds.clearness */
    s16 ground[LANDSCAPE_NCOLS];
    u8 deep[LANDSCAPE_NCOLS]; /* each column's drift of snow, 0..16 */
    struct landscape_sprite sprites[LANDSCAPE_SPRITES];
    struct world_cloud clouds[WORLD_CLOUDS];
};

/* ---- a cell being drawn: its pixels' inks from the front back, NONE where nothing yet covers one (worlds_front.c) */
struct world_cell { s32 x0, y0; u8 ink[LANDSCAPE_CH * LANDSCAPE_CW]; };
/* the background (worlds_back.c) */
void back_land(const struct landscape_view *v, u32 land); /* the tables of a land */
extern u8 back_plain;                                  /* the massif is one ink on the water, however it is lit */
void back_cell(const struct landscape_view *v, struct world_cell *at); /* the land and all behind it, where a pixel is NONE */
/* and the front (worlds_front.c) */
void front_land(const struct landscape_view *v);  /* the near grass, the framing trees' boxes */
void front_cell(const struct landscape_view *v, struct world_cell *at); /* all that stands before the land in the cell at x0, y0 */
struct world_box { s16 x0, x1, y0, y1; };
extern struct world_box framing[WORLD_MOST_FRAME];
s32 plant_rise(const struct world_plant *p);   /* rows a plant reaches over its base */
s32 plant_sink(const struct world_plant *p);   /* and under it */
int falls_here(const struct landscape_view *v, u32 c, u32 *across, u32 *down);
int snowy(s32 c); /* column c is white enough to whiten what stands there */

/* ---- how the animals move (gait.c) */
#include "gait.h"
