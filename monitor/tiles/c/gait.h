/* How the worlds' animals move (gait.c; tiles.gait is the rule). */
#pragma once
#include "chip.h"

/* a slot's animal as the picture has it, GAIT_BYTES of it: x after this step and how it came there from the last, in 16ths of a
   px; the px its feet stand before the ground line; facing left (bit 0), running (1), what it does (4:2), a count (7:5) */
struct walker { s16 x, v; u8 depth, how; };
#define WALKERS ((struct walker *)GRAM(ECO_GAIT_AT))
#define WALKER_LEFT(w) ((w)->how & 1u)
#define WALKER_RUNS(w) ((w)->how >> 1 & 1u)
#define WALKER_ACT(w) ((w)->how >> 2 & 7u)
#define WALKER_COUNT(w) ((w)->how >> 5)

u32 skin_byte(u32 skin, u32 k);                              /* byte k of a skin (tiles.chip.tables.SKIN_FIELDS, then its frames) */
u32 skin_of(u32 who);                                        /* a species' skin in this world */
void gait_forget(void);                                      /* no animal is shown: the next step puts each where its state is */
void gait_step(void);                                        /* after a step of the world */
s32 gait_px(const struct walker *w, s32 phase);              /* where it is, 0..256 into the step */
u32 gait_frame(u32 k, const struct walker *w, u32 skin, s32 phase, u32 t); /* its pose, and over it (<< 8) how high it is */
u32 gait_wings(u32 k, const struct walker *w, u32 skin, s32 phase);        /* a flyer's */
