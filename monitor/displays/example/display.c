/* The smallest display of the worlds, for this computer: every function of tiles/c/display.h, each with what a real monitor would do
   in its place. The canvas is arrays, and time passes when main.c says so. */
#include "display.h"
#include "example.h"

/* ---- time */

u32 example_ms = 1000;

u32 display_ms(void) { return example_ms; } /* a monitor: the firmware's own count of ms */
u32 display_cycles(void) { return example_ms * 1000; } /* a monitor: a timer of the CPU's, so that a tick can stop in time */

/* ---- the canvas */

static u8 palette[LANDSCAPE_GROUPS * LANDSCAPE_PER][3];
static u8 glyphs[2 * LANDSCAPE_NCODES][LANDSCAPE_GLYPH_BYTES]; /* by code: example.py gives 0, 2, 4... */
static struct { u16 code; u8 group; } cells[LANDSCAPE_CELLS];
static u8 ours, shown;

enum canvas_state canvas_take(void) {
    /* a monitor: CANVAS_BUSY while its own menu shows, and CANVAS_EMPTY again after it, or if the firmware has reset the overlay */
    if (ours) return CANVAS_OURS;
    ours = 1; /* a monitor: the overlay's window placed over the whole panel, hidden */
    return CANVAS_EMPTY;
}
u32 canvas_writes(void) { return 0; } /* a monitor: a count of the font loads its firmware makes, if they can reach our glyphs */
void canvas_palette(u32 entry, u32 r, u32 g, u32 b) { palette[entry][0] = (u8)r, palette[entry][1] = (u8)g, palette[entry][2] = (u8)b; }
void canvas_glyph(u32 code, const u8 *bytes) { /* a monitor: into the overlay's font RAM, in the layout its chip wants */
    for (u32 k = 0; k < LANDSCAPE_GLYPH_BYTES; k++) glyphs[code][k] = bytes[k];
}
void canvas_cell(u32 cell, u32 code, u32 group) { /* a monitor: into its code and attribute RAM */
    cells[cell].code = (u16)code, cells[cell].group = (u8)group;
}
void canvas_show(void) { shown = 1; } /* a monitor: the window's enable bit */
void canvas_give(void) { ours = shown = 0; } /* a monitor: the window hidden, and what canvas_take changed put back */

/* ---- the buttons */

u32 buttons_down(void) { return 0; } /* a monitor: its keys, as the firmware last read them */
void buttons_keep(u32 on) { (void)on; } /* a monitor: the firmware's key poll made to answer that none is down */

/* ---- the panel with no source */

int source_seen(void) { return 1; } /* a monitor: whether the input's frames have been coming in the last seconds */
void panel_hold(void) {} /* a monitor: its no-signal countdown kept from starting; what that changed kept in DISPLAY_WORD */
void panel_release(void) {} /* a monitor: that put back, if there is any */

/* ---- what a request answers */

u32 example_answer[2];

void display_answer(u32 first, u32 second) { example_answer[0] = first, example_answer[1] = second; } /* a monitor: to the cable */

/* ---- what a panel would show, which no monitor needs to work out */

int example_picture(u8 *rgb) {
    for (u32 y = 0; y < LANDSCAPE_H; y++)
        for (u32 x = 0; x < LANDSCAPE_W; x++) {
            const u32 cell = y / LANDSCAPE_CH * LANDSCAPE_COLS + x / LANDSCAPE_CW;
            const u32 px = y % LANDSCAPE_CH * LANDSCAPE_CW + x % LANDSCAPE_CW;
            const u32 value = glyphs[cells[cell].code][px / 4] >> (6 - 2 * (px % 4)) & 3;
            for (u32 k = 0; k < 3; k++) *rgb++ = palette[LANDSCAPE_PER * cells[cell].group + value][k];
        }
    return shown;
}
