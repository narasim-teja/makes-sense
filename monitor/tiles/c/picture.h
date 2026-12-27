/* What program.c needs of a picture of its worlds: the whole of what lies between it and the files that draw them
   (tiles.chip.header.PICTURE names those: worlds.c and what it needs). program.c decides when: which cells of which frame,
   when the canvas is set up, when a step may write. The picture decides what, and keeps its view and its canvas's state
   in its own statics; it writes through canvas_palette, canvas_glyph and canvas_cell (display.h).

   A frame is drawn from the world in RAM, through eco_net.h: CLIMATE and TRAIT, GROUND, GLOB, COLUMN with eco_moist and
   eco_kind, eco_creature (the packed state: tiles.chip.state.pack); and from the moment below. From a frame's first cell to its
   last the state is that of one whole step. If the canvas is taken away in the middle of one, the next call is picture_reset and
   picture_glyphs, then a new frame. */
#pragma once
#include "chip.h"

struct picture_moment {
    u32 land, seed;      /* the biome, by its place in the blob (tiles.ecosystem.BIOMES), and the world's seed */
    u32 t;               /* the world's step count: a day is ECO_DAY steps, a year ECO_YEAR, from midnight at midwinter */
    u32 flicker;         /* the ms count over LANDSCAPE_FLICKER_MS: what moves with no step (rain, stars, wings) */
    s32 phase;           /* how far through the movement of the last step this frame is, 0..LANDSCAPE_GLIDE_ONE */
    const u16 *sprouted; /* ms since each column's plant sprouted; LANDSCAPE_LANDED: it has long stood */
};

u32 picture_there(void);                                 /* 0: this image has no picture, and SHOW and CELLS are refused */
void picture_land(u32 land, u32 seed);                   /* a world's scenery, made once: at START and a new world */
void picture_forget(void);                               /* a world starts: how its creatures moved until now is no more */
void picture_step(void);                                 /* a step is done, or a world started: its creatures move on */
void picture_reset(void);                                /* the display holds nothing of ours (SHOW, or the firmware had it) */
void picture_glyphs(void);                               /* load the glyphs every frame counts on */
void picture_again(void);                                /* the next frame draws every cell, whatever it drew before */
void picture_moment(const struct picture_moment *m);     /* a frame's view (m lasts for the call only) */
void picture_palette(void);                              /* its palette, what changed of it */
void picture_open(void);                                 /* its cells come next */
void picture_cells(u32 first, u32 end);                  /* cells first..end-1 of LANDSCAPE_CELLS, in order through the frame */
u32 picture_hash(u32 cell);                              /* what cell was last drawn from (CELLS answers it, for tests) */
