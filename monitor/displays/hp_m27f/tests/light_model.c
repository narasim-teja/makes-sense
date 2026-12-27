/* A model that costs little, in eco_net.c's place for tests/test_eco_program.py: a step only counts, sows and moves, each in the
   stage where the model does, so the program round it can be run for minutes of its own time on the emulator. */
#include "cpu.h"
#include "eco_net.h"

void eco_creature(u32 slot, struct eco_creature *out) {
    const u32 *w = (u32 *)GRAM(ECO_CREATURE_AT) + ECO_CREATURE_WORDS * slot;
    out->x = (s32)w[0];
    out->alive = w[2] & 1;
    out->who = out->mode = out->age = 0, out->energy = 0, out->heading = 1;
}

void eco_new(u32 land, u32 seed) {
    WORLD(ECO_W_MAGIC) = ECO_MAGIC;
    WORLD(ECO_W_T) = seed & 0xFF;
    WORLD(ECO_W_SEED) = seed;
    WORLD(ECO_W_ACTION) = 0;
    WORLD(ECO_W_LAND) = land;
    WORLD(ECO_W_STEPS) = 0;
    WORLD(ECO_W_STAGE) = 0;
    for (u32 k = 0; k < ECO_STATE_WORDS; k++) ((u32 *)GRAM(ECO_GLOB_AT))[k] = 0;
    u32 *w = (u32 *)GRAM(ECO_CREATURE_AT);
    w[0] = 100u << 16, w[2] = 1;
}
void eco_start(u32 land) { eco_new(land, ECO_SEED); }
u32 eco_next_seed(u32 ms) { return ms & 0xFFFFFF; }

u32 eco_stage(u32 stage) {
    const u32 step = WORLD(ECO_W_STEPS);
    for (u32 k = 0; stage >= ECO_STAGE_COLUMNS && k < 4000; k++) (void)ticks(); /* ~8 ms of the test's timer: more than a tick for the three */
    if (stage == ECO_STAGE_COLUMNS) {
        GLOB(RAIN) = (s32)step + 1;
        COLUMN(step % ECO_COLS, MOIST_KIND) = 1 << ECO_KIND_SHIFT;
    }
    if (stage < ECO_STAGES - 1) return 0;
    GLOB(WIND) = (s32)step + 1;
    ((u32 *)GRAM(ECO_CREATURE_AT))[0] += 4u << 16;
    WORLD(ECO_W_T)++;
    WORLD(ECO_W_STEPS)++;
    return 1;
}

u32 eco_hash(void) { return WORLD(ECO_W_STEPS); }
