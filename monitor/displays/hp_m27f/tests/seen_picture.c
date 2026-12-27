/* A picture that draws nothing and notes what it is asked, in the worlds' place for tests/test_eco_program.py. The light
   model writes rain in the columns' stage and wind in the last, both the step's number: a frame that sees them differ, or
   sees either change, was drawn from two steps (torn). */
#include "cpu.h"
#include "eco_net.h"
#include "picture.h"

u32 seen_land, seen_seed, seen_lands, seen_t, seen_begun, seen_done, seen_torn, seen_again, seen_sprouts, seen_moved;
s32 seen_phase;
static s32 rain;
static u32 next, whole; /* whole: the next frame draws every cell, and costs what that costs */

static void look(void) {
    if ((GLOB(RAIN) != GLOB(WIND)) | (GLOB(RAIN) != rain)) seen_torn++;
}

u32 picture_there(void) { return 1; }
void picture_land(u32 land, u32 seed) { seen_land = land, seen_seed = seed, seen_lands++; }
void picture_forget(void) { seen_moved = (u32)-1; } /* the step that follows puts them where they start */
void picture_step(void) { seen_moved++; }
void picture_reset(void) { next = 0, whole = 1; }
void picture_glyphs(void) {}
void picture_again(void) { seen_again++, whole = 1; }
void picture_moment(const struct picture_moment *m) {
    seen_t = m->t, seen_phase = m->phase;
    seen_sprouts = 0;
    for (u32 k = 0; k < ECO_COLS; k++) seen_sprouts += m->sprouted[k] < LANDSCAPE_LANDED - 1u;
    if ((m->land != seen_land) | (m->seed != seen_seed)) seen_torn++;
    rain = GLOB(RAIN);
    next = 0, seen_begun++;
    look();
}
void picture_palette(void) { look(); }
void picture_open(void) {}
void picture_cells(u32 first, u32 end) {
    look();
    if (first != next) seen_torn++;
    next = end;
    /* a cell costs time, as a reading moves the test's timer on: ~12 ms a frame, ~36 one that draws every cell */
    for (u32 k = 0; k < (end - first) * (whole ? 30 : 10); k++) (void)ticks();
    if (end == LANDSCAPE_CELLS) seen_done++, whole = 0;
}
u32 picture_hash(u32 cell) { return cell; }
