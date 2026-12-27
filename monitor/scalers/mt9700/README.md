# MT9700

The MediaTek/MStar MT9700 is the scaler in the HP M27f: the chip that turns
the input signal into the panel's picture and draws the on-screen menu. This
package is that chip as its firmware drives it, written down so another
firmware for it can use the same facts. They were read from the HP M27f
firmware's code (see `../../displays/hp_m27f/`). The worlds draw through this
OSD on that monitor, and `osd.py` says which facts were measured on its screen.

| Module | Job |
|---|---|
| `mt9700/riu.py` | Register addressing: register N is at `0xA0000000 + 2N - (N & 1)`, with a sub-bank select in bits 31:24. |
| `mt9700/osd.py` | The OSD engine: the one data port and its targets, the eight windows' register blocks, the font-RAM address and the font-RAM cell format (1, 2 and 3 bpp). |
| `mt9700/draw.py`, `c/osd_draw.c` | Drawing in the OSD: the register writes that load a glyph, a cell and a palette entry, in Python and in C. |
| `mt9700/scaler.py`, `c/scaler.c` | The scaler's own registers behind their bank select, and the frame edge that shows a source is sending. |
| `mt9700/header.py` | The names of all these for the C. |

What the OSD is: up to 8 windows of 12x18-pixel cells over the picture. Each
cell holds a code and an attribute; the code picks a glyph in font RAM, drawn
at 1, 2 or 3 bits per pixel through a 256-entry RGB palette. Cells and glyphs
share one memory, so a glyph can overwrite cells and cells a glyph
(`osd.slots_under`).

Open: the font-RAM layout and colours of 3-bpp cells, bit 1 of the attribute
at 2 bpp, and the OSD-wide enable.

```
uv run ruff format . && uv run ruff check . && uv run pytest
```
