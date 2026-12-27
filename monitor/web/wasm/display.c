/* A display for the page (tiles/c/display.h): it has no screen of cells, no buttons and no source, and its time is the page's. The
   program's own tick and requests are never called here: web.c drives it a piece at a time. */
#include "display.h"
#include "web.h"

u32 display_ms(void) { return web_ms; }
u32 display_cycles(void) { return 0; }

enum canvas_state canvas_take(void) { return CANVAS_BUSY; }
u32 canvas_writes(void) { return 0; }
void canvas_palette(u32 entry, u32 r, u32 g, u32 b) { (void)entry, (void)r, (void)g, (void)b; }
void canvas_glyph(u32 code, const u8 *bytes) { (void)code, (void)bytes; }
void canvas_cell(u32 cell, u32 code, u32 group) { (void)cell, (void)code, (void)group; }
void canvas_show(void) {}
void canvas_give(void) {}

u32 buttons_down(void) { return 0; }
void buttons_keep(u32 on) { (void)on; }

int source_seen(void) { return 1; }
void panel_hold(void) {}
void panel_release(void) {}

void display_answer(u32 first, u32 second) { (void)first, (void)second; }
