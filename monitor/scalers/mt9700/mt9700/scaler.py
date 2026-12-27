"""The scaler's own registers: one bank, 0x102F, of many sub-banks. Byte 0 of the bank picks the sub-bank the rest of it shows.

Read from the HP M27f firmware's code and measured on that monitor. The firmware's interrupts write the select byte too, so a
program that changes it does so with interrupts off, and puts it back.
"""

# the byte that picks the sub-bank; the bank's other bytes are at this plus their offset
SCALER_SELECT = 0x102F00
# (sub-bank, offset, bit): set and cleared once a frame of the input. It stops when no source is sending.
FRAME_EDGE = (0x00, 0x90, 0x80)
# The luma histogram: 32 bins of 16 bits, one count per 64 pixels of a bin, and the byte that arms it.
HIST_BINS = (8, 0xC0)  # sub-bank, offset of the first
HIST_CONTROL = (7, 0xB8)  # sub-bank, offset
