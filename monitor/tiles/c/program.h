/* The program round the worlds (program.c), as a display calls it.

   In order: once the statics are 0, and again whenever the image is replaced, program_forget(). Then the requests START (a land), RUN 1
   and SHOW 1, and from then on program_tick() from the monitor's own main loop, as often as it can: 8 ms apart on the HP M27f, whose
   steps are 250 ms apart. Every other request may come between any two ticks. */
#pragma once
#include "chip.h"

void program_forget(void);           /* RAM may hold anything, another image's world too: there is none now, and nothing is held */
void program_request(u32 asked);     /* what a computer asks: op | argument << 8 (tiles.chip.program.OPS; program.c says what each does) */
void program_tick(void);             /* goes on with the world and its picture, for about Display.tick_ms */

/* The pieces of a tick, for a display that keeps its own time (web/wasm/web.c). */
void program_start(u32 land);        /* a land's first world */
void program_new(u32 land, u32 seed); /* a world from a 24-bit seed */
u32 program_stage(void);             /* the step's next stage; 1 when the step is done */
u32 program_step_ms(void);           /* the ms from a step to the next */
/* The moment a frame shows, its palette written: the world now, at this ms (display_ms's); `clock`, in ms too, moves what moves with
   no step: rain, stars, wings. */
void program_look(u32 ms, u32 clock);
