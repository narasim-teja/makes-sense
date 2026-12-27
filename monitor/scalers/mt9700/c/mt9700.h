/* The MT9700 from C: drawing in its OSD (osd_draw.c) and the sign of a source (scaler.c). mt9700.draw is the rule for the first, and
   mt9700.header gives chip.h the registers. */
#pragma once
#include "chip.h"

void osd_put(u32 reg, u32 v);                          /* a register's byte */
void osd_put_masked(u32 reg, u32 v, u32 mask);         /* the bits of it in mask */
void osd_write16(u32 reg, u32 v);                      /* a 16-bit register */
void osd_load_font(u32 slot, const u8 *bytes, u32 n);  /* n bytes of font RAM from a slot's start */
void osd_put_cell(u32 cell, u32 code, u32 attribute);
void osd_palette_from(u32 entry);                      /* the entries that follow are written from this one on */
void osd_palette_entry(u32 r, u32 g, u32 b);

/* The input's frame edge bit: set and cleared once a frame, it stands still while no source is sending. */
u32 scaler_frame_edge(void);
