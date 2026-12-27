/* The model's step in integers (eco_net.c), and how the world lies in RAM (tiles.chip.state.pack). A display gives memory.h, two
   macros:
   - GRAM(a), a u8 *: the RAM at address a of the plan (tiles.chip.ram.Regions). a is a multiple of 4 for a word, of 2 for a half,
     and so must the pointer be.
   - BLOB(off), a const u8 *: byte off of the blob, which begins on a word.
   Both are read and written as words, halves and bytes of the same memory, little-endian, as the blob is: a chip that loads data
   big-endian cannot run this. */
#pragma once
#include "chip.h"
#include "memory.h"

/* The head's words (tiles.chip.plan.WORLD_HEAD), then the land and the state. */
#define WORLD(k) (*(volatile u32 *)GRAM(ECO_HEAD_AT + 4 * (k)))
/* The land: a climate and four species' traits at 2**14, the ground's lines in px at 2**16. */
#define CLIMATE(k) ((s32)((s16 *)GRAM(ECO_CLIMATE_AT))[k])
#define TRAIT(who, k) ((s32)((s16 *)GRAM(ECO_TRAITS_AT))[ECO_TRAITS * (who) + (k)])
#define GROUND(c) ((s32 *)GRAM(ECO_GROUND_AT))[c]
/* The state: rain, wind, warmth (Q24) and the water's line (px at 2**16); a column's four words; a creature's three. */
enum { RAIN, WIND, WARMTH, WATER };
#define GLOB(k) ((s32 *)GRAM(ECO_GLOB_AT))[k]
enum { MOIST_KIND, GROWTH, HEALTH, SNOW };
#define COLUMN(c, k) ((s32 *)GRAM(ECO_COLUMN_AT))[ECO_COLUMN_WORDS * (c) + (k)]
static inline s32 eco_moist(u32 c) { return COLUMN(c, MOIST_KIND) & ((1 << ECO_KIND_SHIFT) - 1); }
static inline u32 eco_kind(u32 c) { return (u32)COLUMN(c, MOIST_KIND) >> ECO_KIND_SHIFT; }

struct eco_creature {
    u32 alive, who, mode, age;
    s32 x, energy, heading; /* px at 2**16, Q24, -1 or 1 (0: a free slot) */
};
void eco_creature(u32 slot, struct eco_creature *out);

/* The columns a step moves, the first and how many: those whose third it is (tiles.ecosystem.THIRD). */
u32 eco_third_from(void);
u32 eco_third_count(void);

/* The world's clocks (tiles.ecointeger): how far through a period of so many steps it is, a turn at 2**16, and a turn's sine
   at 2**14. */
u32 eco_turn(u32 period);
s32 eco_sine(u32 turn);

/* A new world in biome `land` of the blob from a 24-bit seed (tiles.ecostart); its first, from ECO_SEED; the seed of the
   next one, asked for at this ms. A start leaves RUNNING, which is the program's, and DISPLAY as they are. */
void eco_new(u32 land, u32 seed);
void eco_start(u32 land);
u32 eco_next_seed(u32 ms);
/* Run stage k of the step (returns 1 when the step is done). */
u32 eco_stage(u32 stage);
/* A hash of the state (FNV-1a over its words). */
u32 eco_hash(void);
