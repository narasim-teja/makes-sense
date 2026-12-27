/* memory.h (eco_net.h) where there is no chip: a browser, or the computer at hand. RAM and the blob are arrays, defined in memory.c,
   and the plan's addresses begin at 0 (tiles.chip.host). Both kinds of machine are little-endian. */
#pragma once

extern u8 host_ram[HOST_RAM], host_blob[HOST_BLOB];
#define GRAM(a) (host_ram + (a))
#define BLOB(off) ((const u8 *)host_blob + (off))
