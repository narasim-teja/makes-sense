"""The RAM the firmware leaves free, by region.

The firmware's statics end near 0xB0002B50 and its stack grows down from 0xB000BFFC. Between them lies what nothing of the
firmware's touches: the stub's scratch, then the regions below. The program's statics and the stub's control words lie between
WORLD and SHARED. The stub's research commands (hp_m27f.research) write WORK and SLOTS too: none of them may run while a world
does."""

from tiles.chip.ram import Area

SCRATCH = 0xB0002F00  # the stub's own: a return address, SR, counts, pointers, a start time
WORK = Area(0xB0003000, 0x4000)
SLOTS = Area(0xB0007000, 0x400)
WORLD = Area(0xB0007400, 0xC00)
STATICS = Area(0xB0008000, 0x1F00)  # the program's own (hp_m27f.far)
CONTROL = Area(0xB0009F00, 0x100)  # the stub's control words
SHARED = Area(0xB000A000, 0x800)  # below the stack's worst reach
REGIONS = (WORK, SLOTS, WORLD, SHARED)

# the words the stub's hooks write, at the end of WORLD: the count of font writes and the buttons' two (hp_m27f.stub)
FONTS = Area(0xB0007FF4, 4)
KEYS = Area(0xB0007FF8, 8)
