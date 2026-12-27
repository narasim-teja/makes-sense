/* What a display does for the worlds' program (program.c): the whole of what lies between the two.

   To bring the worlds to another monitor, write these functions for it, a memory.h (eco_net.h says what is in it), and its numbers
   in Python (tiles.chip.header.Display). displays/example/ is the smallest there is, to copy and change;
   displays/hp_m27f/far/display.c is a real monitor's. program.h says what the display calls, and in what order.

   All of this is called from program_tick(), program_request() and program_forget(), never from an interrupt.

   What the shared C needs besides:
   - A GNU C compiler (GCC or clang), for a line of inline assembly in worlds.h and a few __attribute__s. It may call memset and
     memcpy of itself: where there is no C library, the display brings them.
   - Statics of its own, 7,740 bytes on the AEON, besides the RAM of the plan (tiles.chip.ram.Regions). They are 0 before the first
     call and are made 0 again whenever the image in flash is replaced: RAM may outlast an image.
   - Its caller's stack: 1,044 bytes at the deepest, measured on the AEON's code, and what an interrupt puts on top. */
#pragma once
#include "chip.h"
#include "memory.h"

/* ---- time */
u32 display_ms(void);     /* counts ms, and never goes back but to wrap at 2**32 */
/* A finer count, for how long things take: Display.cycles_per_ms to a ms, wrapping at 2**32. It may be coarse, or never move: then
   a tick does all that is due, a whole frame and a whole step, however long that is. */
u32 display_cycles(void);

/* ---- the canvas: 40 x 15 cells of 12 x 18 px (LANDSCAPE_COLS and so on), each in four colours

   A cell shows a glyph, two bits a px, in one of 64 groups of four palette entries: 256 entries, all the canvas's. What is written
   counts at once and in order: a cell may name a glyph written just before it. No glyph is written while a cell shows it,
   but for the four every frame counts on when canvas_writes says they may be gone. */
enum canvas_state {
    CANVAS_BUSY,  /* the monitor's own firmware has the screen: nothing is written now, and it is asked again next time */
    CANVAS_OURS,  /* it is as the last writes left it */
    CANVAS_EMPTY, /* it was made ready just now, out of sight: the first time, after BUSY, after canvas_give, or when the firmware has
                     changed what it needs. Every glyph, cell and entry is then written again */
};
enum canvas_state canvas_take(void); /* asked every time before anything is written */
/* For a display whose firmware may write where our glyphs are, with none of its windows showing: any number that has changed since.
   The glyphs are then loaded again. Where nobody else writes there, 0 always. */
u32 canvas_writes(void);
void canvas_palette(u32 entry, u32 r, u32 g, u32 b); /* 0..255 each. Entry 4 g + v is what a px of value v shows in group g */
/* One of Display.codes, and no other. LANDSCAPE_GLYPH_BYTES of px, row by row, four a byte, the first in its top bits */
void canvas_glyph(u32 code, const u8 *bytes);
void canvas_cell(u32 cell, u32 code, u32 group); /* cell 0 is the top left one, 39 the end of its row, 40 the start of the next */
void canvas_show(void);                          /* a whole frame has been written: it is to be seen, if it was not */
void canvas_give(void); /* the screen is the firmware's again, as before canvas_take; it may be asked though nothing was taken */

/* ---- the buttons, by what they do

   Four of the monitor's own, whichever suit; one that has none answers 0 always, and its worlds are driven by requests alone. World
   mode (tiles.chip.buttons) gives them to the worlds: a short press does what the name says. SUN and SEEDS held together start it,
   RAIN held long ends it so that the firmware's menu can open, SEEDS held long makes a new world. */
enum { BUTTON_RAIN = 1, BUTTON_SUN = 2, BUTTON_SEEDS = 4, BUTTON_CALL = 8 };
u32 buttons_down(void);    /* those held down now, together */
void buttons_keep(u32 on); /* 1: the firmware is to see them released, until told 0. Told every tick */

/* ---- the panel with no source

   In world mode the picture stays lit when the source goes. A display that cannot tell answers 1, and is never asked to hold. */
int source_seen(void);    /* 1 while a source is sending; 0 only once none has been for a few seconds. Asked every tick */
void panel_hold(void);    /* the panel is to stay lit. Told every tick while it is */
void panel_release(void); /* the firmware decides again. Told every tick while a source is seen, held or not: it does no harm then */

/* ---- what a request answers: two words, by its op (program.c). The caller of program_request makes them 0 first */
void display_answer(u32 first, u32 second);

/* ---- a word of RAM for the display itself, such as what it must put back when it lets the panel go. The program never reads or
   writes it, it lasts as long as the RAM of the plan does, and it is at the same place in every image: a new one finds what the last one kept. */
#define DISPLAY_WORD (*(volatile u32 *)GRAM(ECO_HEAD_AT + 4 * ECO_W_DISPLAY))
