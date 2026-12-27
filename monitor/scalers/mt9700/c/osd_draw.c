/* Drawing in the MT9700's OSD: a glyph into font RAM, a cell's code and attribute, palette entries (mt9700.draw is the rule). */
#include "cpu.h"
#include "mt9700.h"

void osd_put(u32 reg, u32 v) { REG8(RIU(reg)) = (u8)v; }
void osd_put_masked(u32 reg, u32 v, u32 mask) {
    u32 old = REG8(RIU(reg));
    REG8(RIU(reg)) = (u8)((old & ~mask) | v);
}
void osd_write16(u32 reg, u32 v) { /* the low byte last: it completes the value */
    osd_put(reg + 1, v >> 8);
    osd_put(reg, v & 0xFF);
}
static void port(u32 p) { osd_put_masked(OSD_SELECT_REG, p, OSD_PORT_MASK); }

void osd_load_font(u32 slot, const u8 *bytes, u32 n) {
    osd_put_masked(OSD_FONT_MODE_REG, 0x00, 0xC0);
    port(PORT_ADDRESS);
    osd_write16(OSD_DATA_REG, FONT_FIRST + FONT_STEP * slot);
    port(PORT_FONT);
    for (u32 i = 0; i < n; i++) osd_put(OSD_DATA_REG, bytes[i]);
}

void osd_put_cell(u32 cell, u32 code, u32 attribute) {
    port(PORT_ADDRESS);
    osd_write16(OSD_DATA_REG, cell);
    port(PORT_ATTR);
    osd_put(OSD_DATA_REG, attribute);
    port(PORT_ADDRESS);
    osd_write16(OSD_DATA_REG, cell);
    port(PORT_CODE);
    osd_put_masked(OSD_CODE_HIGH_REG, code >> 8, 0x0F);
    osd_put(OSD_DATA_REG, code & 0xFF);
}

void osd_palette_from(u32 entry) {
    port(OSD_PORT_PALETTE_INDEX);
    osd_put(OSD_DATA_REG, entry);
    port(OSD_PORT_PALETTE);
}
void osd_palette_entry(u32 r, u32 g, u32 b) {
    osd_put(OSD_DATA_REG, b);
    osd_put(OSD_DATA_REG, g);
    osd_put(OSD_DATA_REG, r);
}
