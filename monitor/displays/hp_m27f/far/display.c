/* What the M27f does for the worlds' program: tiles/c/display.h, done with HP's firmware round it. The numbers are
   hp_m27f.display's (window 5, the theme), hp_m27f.buttons' and hp_m27f.stub's. */
#include "display.h"
#include "far.h"
#include "mt9700.h"

/* ---- time: the firmware's ms count, and the tick timer with it ---- */

u32 display_ms(void) { return REG32(MS_COUNTER); }

u32 display_cycles(void) {
    u32 ms, tick;
    return clock_read(&ms, &tick);
}

/* ---- the canvas: window 5, which the firmware never uses ----

   While one of the firmware's windows shows, ours is hidden and the code-depth thresholds are the firmware's again, for it loads the
   glyphs it needs. The firmware also resets window 5 and the thresholds on a change of signal. After either everything is set up
   again, the window hidden until a frame is whole. */
#define FIELD(off) WINDOW_REG(CANVAS_WINDOW, off)
static u8 depth[4];        /* the thresholds as found, put back when the canvas is given up */
static u8 ours, depth_ours; /* the canvas is set up; the thresholds are ours */

/* The first code drawn at 2 bpp, then the first at 3 (two bytes each): ours are 2 bpp from CANVAS_FIRST_CODE up, none 3. */
static void depth_take(void) {
    if (!depth_ours)
        for (u32 i = 0; i < 4; i++) depth[i] = REG8(RIU(OSD_DEPTH_REG + i));
    depth_ours = 1;
    osd_put(OSD_DEPTH_REG, CANVAS_FIRST_CODE & 0xFF);
    osd_put_masked(OSD_DEPTH_REG + 1, CANVAS_FIRST_CODE >> 8, 0x0F);
    osd_put(OSD_DEPTH_REG + 2, 0xFF);
    osd_put_masked(OSD_DEPTH_REG + 3, 0x0F, 0x0F);
}

static void depth_give(void) {
    for (u32 i = 0; i < 4 && depth_ours; i++) osd_put(OSD_DEPTH_REG + i, depth[i]);
    depth_ours = 0;
}

static void hide(void) { osd_put_masked(FIELD(0x00), 0x00, 0x01); }

static int firmware_window(void) { /* one of the firmware's windows shows */
    for (u32 i = 0; i < FIRMWARE_WINDOWS; i++)
        if (REG8(RIU(WINDOW_REG(firmware_windows[i], 0))) & 1) return 1;
    return 0;
}

static int intact(void) { /* what set_up set is still there */
    return REG8(RIU(FIELD(0x10))) == (CANVAS_CELL_BASE & 0xFF) && REG8(RIU(FIELD(0x11))) == CANVAS_CELL_BASE >> 8 &&
           REG8(RIU(FIELD(0x12))) == LANDSCAPE_COLS && REG8(RIU(OSD_DEPTH_REG + 2)) == 0xFF;
}

/* The firmware keeps which palette theme it last loaded and loads one only when it differs. Ours overwrites every entry, so it is
   made to forget: its next page loads its own again. */
static void theme_forgotten(void) { REG8(THEME_LOADED) = 0; }

static void set_up(void) {
    const u32 zoom = (CANVAS_ZOOM - 1) << 14; /* in the end registers' top bits */
    hide();
    theme_forgotten();
    depth_take();
    osd_write16(FIELD(0x02), CANVAS_FIELD_02);
    osd_write16(FIELD(0x0C), CANVAS_FIELD_0C);
    osd_write16(FIELD(0x14), CANVAS_FIELD_14);
    osd_write16(FIELD(0x10), CANVAS_CELL_BASE);
    osd_write16(FIELD(0x12), LANDSCAPE_COLS);
    osd_write16(FIELD(0x04), 0);
    osd_write16(FIELD(0x06), 0);
    osd_write16(FIELD(0x08), zoom | LANDSCAPE_W * CANVAS_ZOOM);
    osd_write16(FIELD(0x0A), zoom | LANDSCAPE_H * CANVAS_ZOOM);
    osd_write16(FIELD(0x00), CANVAS_FIELD_00 & ~1u);
}

enum canvas_state canvas_take(void) {
    if (firmware_window()) {
        if (ours) hide(), depth_give();
        ours = 0;
        return CANVAS_BUSY;
    }
    if (ours && intact()) return CANVAS_OURS;
    set_up();
    ours = 1;
    return CANVAS_EMPTY;
}

/* The firmware's font writes, as the stub's fonts routine counts them (hp_m27f.stub.FONTS). */
u32 canvas_writes(void) { return REG32(FONTS_AT); }

void canvas_palette(u32 entry, u32 r, u32 g, u32 b) {
    osd_palette_from(entry);
    osd_palette_entry(r, g, b);
}
void canvas_glyph(u32 code, const u8 *bytes) { osd_load_font(code, bytes, LANDSCAPE_GLYPH_BYTES); }
void canvas_cell(u32 cell, u32 code, u32 group) { osd_put_cell(CANVAS_CELL_BASE + cell, code, group * OSD_ATTRIBUTE_STEP); }
void canvas_show(void) { osd_put_masked(FIELD(0x00), 0x01, 0x01); }

/* The window hidden and as it was before any write (display.WINDOW_BEFORE), the theme's own entries back. */
void canvas_give(void) {
    hide();
    for (u32 off = 0x00; off < 0x1C; off += 2) osd_write16(FIELD(off), off == 0x02 ? CANVAS_BEFORE_02 : 0);
    osd_palette_from(0);
    for (u32 k = 0; k < THEME_ENTRIES; k++) {
        const u32 at = THEME_TABLE + 4 * k;
        osd_palette_entry(REG8(at), REG8(at + 1), REG8(at + 2));
    }
    theme_forgotten();
    depth_give();
    ours = 0;
}

/* ---- the buttons ----

   The stub keeps the firmware key poll's last byte (active low) beside a word that, set to the magic, makes the firmware see the
   buttons released (hp_m27f.stub.keys_source). The word is written every tick: never left set by an image that has gone. */
static const u8 key_bit[4] = {KEY0, KEY1, KEY2, KEY3}; /* from the left: BUTTON_RAIN, SUN, SEEDS, CALL */

u32 buttons_down(void) {
    u32 down = 0, poll = ~(u32)REG8(KEYS_AT + 4);
    for (u32 k = 0; k < 4; k++)
        if (poll & key_bit[k]) down |= 1u << k;
    return down;
}

void buttons_keep(u32 on) { REG32(KEYS_AT) = on ? KEYS_MAGIC : 0; }

/* ---- the panel with no source ---- */

/* A source is sending while its frame edge bit is seen both set and clear within LOST_MS. */
int source_seen(void) {
    static u32 set_ms, clear_ms, asked_ms;
    u32 ms = display_ms();
    if (ms - asked_ms >= LOST_MS) set_ms = clear_ms = ms; /* nobody looked: it counts as there until LOST_MS pass without it */
    asked_ms = ms;
    if (scaler_frame_edge()) set_ms = ms;
    else clear_ms = ms;
    return ms - set_ms < LOST_MS && ms - clear_ms < LOST_MS;
}

/* The firmware's burn-in flag, set as its burn-in entry 0x39F9F sets it: the no-signal countdown is then never armed. Its byte is
   saved first, in the display's word: under BURN_IN_HELD in the top half, so that no other word looks held. The flag alone is put
   back: the byte's other bits are the firmware's all along. */
static int saved(void) { return DISPLAY_WORD >> 16 == BURN_IN_HELD; }

void panel_hold(void) {
    if (!saved()) DISPLAY_WORD = BURN_IN_HELD << 16 | REG8(BURN_IN_AT);
    REG8(BURN_IN_AT) = (u8)(REG8(BURN_IN_AT) | BURN_IN_BIT);
}

void panel_release(void) {
    if (!saved()) return;
    REG8(BURN_IN_AT) = (u8)((REG8(BURN_IN_AT) & ~BURN_IN_BIT) | (DISPLAY_WORD & BURN_IN_BIT));
    DISPLAY_WORD = 0;
}

/* ---- what a request answers ---- */

void display_answer(u32 first, u32 second) { far_answer.cycles = first, far_answer.sum = second; }
