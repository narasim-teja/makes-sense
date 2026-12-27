/* The monitor's worlds behind a few functions a page can call: the shared program (tiles/c: when things happen, the model's step, the
   picture), the very C the chip runs, built for the browser by build.sh. display.c is what it has here for a display.

   A page puts the blob at web_blob(), starts a land, then steps and asks for frames. It steps when program_step_ms() have passed for
   it, however long that took: the program's own time stands still between. A frame is asked for by layer: the inks
   of every pixel of one layer with nothing before it, in web_colours(). Laid over one another they are the picture
   (tests/world.test.ts); the monitor shows the same inks through its cells of four colours. */
#include <string.h>
#include "worlds.c"
#include "program.h"
#include "web.h"

#define EXPORT(name) __attribute__((export_name(#name))) name
enum { UNITS = 1024 };

static u8 picture[LANDSCAPE_H][LANDSCAPE_W];
u32 web_ms; /* display_ms: when the last step was done */

u8 *EXPORT(web_blob)(void) { return host_blob; }
u32 EXPORT(web_blob_room)(void) { return HOST_BLOB; }
u32 EXPORT(web_width)(void) { return LANDSCAPE_W; }
u32 EXPORT(web_height)(void) { return LANDSCAPE_H; }
u32 EXPORT(web_water)(void) { return LANDSCAPE_WATER; }
u32 EXPORT(web_layers)(void) { return WEB_LAYERS; }
u32 EXPORT(web_inks)(void) { return WORLD_NINKS; }

/* ---- the world */

/* A new world in this land, from this seed; 0: the seed the monitor's first world has. */
void EXPORT(web_start)(u32 land, u32 seed) {
    memset(host_ram, 0, sizeof host_ram);
    if (seed) program_new(land, seed);
    else program_start(land);
}

u32 EXPORT(web_time)(void) { return WORLD(ECO_W_T); }
u32 EXPORT(web_day)(void) { return ECO_DAY; }
u32 EXPORT(web_press_steps)(void) { return PRESS_STEPS; }
u32 EXPORT(web_hash)(void) { return eco_hash(); }

/* ---- what the model holds: how strongly each hidden unit fired in the last step, 0..255 */

static u8 lit[UNITS];
static u32 unit_from[ECO_LAYERS]; /* a layer's first unit in it */

/* the mean of a layer's rows, those in the mask, as its stage left them in RAM */
static void hold(u32 layer, u32 at, u32 rows) {
    const u32 n = eco_layers[layer].outputs;
    for (u32 o = 0; o < n; o++) {
        u32 sum = 0, many = 0;
        for (u32 r = 0; r < 32; r++)
            if (rows >> r & 1) sum += GRAM(at)[r * n + o], many++;
        lit[unit_from[layer] + o] = (u8)(many ? sum / many : 0);
    }
}

static void hold_stage(u32 stage, u32 there, u32 columns) {
    const u32 free_slots = ((1u << ECO_SLOTS) - 1) & ~there;
    if (stage == ECO_STAGE_WEATHER) hold(ECO_L_GLOB0, ECO_GLOB0_AT, 1), hold(ECO_L_GLOB1, ECO_GLOB1_AT, 1);
    else if (stage == ECO_STAGE_BODY) hold(ECO_L_BODY0, ECO_BODY0_AT, there), hold(ECO_L_BODY1, ECO_BODY1_AT, there), hold(ECO_L_BODY2, ECO_BODY_AT, there);
    else if (stage == ECO_STAGE_COL1) hold(ECO_L_COL1, ECO_COL1_AT, columns << 1); /* its first row is the neighbour's */
    else if (stage == ECO_STAGE_COL2) hold(ECO_L_COL2, ECO_COL2_AT, columns);
    else if (stage == ECO_STAGE_COLUMNS) hold(ECO_L_KIND0, ECO_KIND0_AT, columns);
    else if (stage == ECO_STAGE_ACT) hold(ECO_L_DO0, ECO_DO0_AT, there);
    else if (stage == ECO_STAGE_FATE) hold(ECO_L_FATE0, ECO_FATE0_AT, there), hold(ECO_L_FATE1, ECO_FATE1_AT, there), hold(ECO_L_COME0, ECO_COME0_AT, free_slots);
}

u8 *EXPORT(web_lit)(void) { return lit; }
u32 EXPORT(web_units)(void) {
    u32 at = 0;
    for (u32 l = 0; l < ECO_LAYERS; l++) unit_from[l] = at, at += eco_layers[l].outputs;
    return at <= UNITS ? at : 0;
}
u32 EXPORT(web_unit_from)(u32 layer) { return unit_from[layer]; }

/* One step of the world under a button (tiles.garden.ACTIONS; 0: none). */
void EXPORT(web_step)(u32 action) {
    u32 there = 0;
    const u32 columns = (1u << eco_third_count()) - 1;
    for (u32 k = 0; k < ECO_SLOTS; k++) {
        struct eco_creature c;
        eco_creature(k, &c);
        there |= (c.alive && c.mode != ECO_CAUGHT) << k;
    }
    web_ms += program_step_ms();
    WORLD(ECO_W_ACTION) = action;
    for (u32 done = 0; !done;) {
        const u32 stage = WORLD(ECO_W_STAGE);
        done = program_stage();
        hold_stage(stage, there, columns);
    }
}

/* ---- the weights, for drawing: layer l's rows are its units; its columns what each reads */

u32 EXPORT(web_model_layers)(void) { return ECO_LAYERS; }
u32 EXPORT(web_rows)(u32 l) { return eco_layers[l].outputs; }
static u32 own_columns(const struct eco_layer *e) { return e->first ? (u32)e->own * e->taps : e->inputs; }
u32 EXPORT(web_columns)(u32 l) { return own_columns(&eco_layers[l]) + (eco_layers[l].ws ? ECO_SHARED * eco_layers[l].taps : 0u); }
s32 EXPORT(web_weight)(u32 l, u32 row, u32 column) {
    const struct eco_layer *e = &eco_layers[l];
    const u32 own = own_columns(e), padded = (ECO_SHARED + 3) & ~3u;
    if (column >= own) return ((const s8 *)BLOB(e->ws + row * e->shared_stride))[(column - own) / ECO_SHARED * padded + (column - own) % ECO_SHARED];
    const u8 *at = BLOB(e->w + row * e->stride);
    return e->wide ? ((const s16 *)at)[column] : ((const s8 *)at)[column];
}

/* ---- the picture */

/* The moment a frame shows: ms after the last step, and the page's own clock for what moves with no step. */
void EXPORT(web_frame)(u32 ms, u32 clock) {
    const u32 most = program_step_ms(); /* the next step is due */
    program_look(web_ms + (ms < most ? ms : most), clock);
}

/* the colour of every ink in this frame, three bytes each */
u8 *EXPORT(web_colours)(void) { return GRAM(ECO_COLOURS_AT); }

static void lay(struct world_cell *one) {
    for (s32 j = 0; j < SV(CH); j++) memcpy(&picture[one->y0 + j][one->x0], &one->ink[SV(CW) * j], LANDSCAPE_CW);
}

/* The frame's inks in one layer, 255 where it is open. */
u8 *EXPORT(web_layer)(u32 layer) {
    for (s32 c = 0; c < SV(CELLS); c++) {
        struct world_cell one = {SV(CW) * (c % SV(COLS)), SV(CH) * (c / SV(COLS)), {0}};
        if (layer < WEB_BIRDS) web_back(&view, &one, layer);
        else web_front(&view, &one, layer);
        lay(&one);
    }
    return &picture[0][0];
}

/* The whole picture as the monitor's program makes it. */
u8 *EXPORT(web_whole)(void) {
    for (s32 c = 0; c < SV(CELLS); c++) {
        struct world_cell one = {SV(CW) * (c % SV(COLS)), SV(CH) * (c / SV(COLS)), {0}};
        front_cell(&view, &one);
        back_cell(&view, &one);
        lay(&one);
    }
    return &picture[0][0];
}
