/* The worlds' tables (tiles.chip.tables.c_source), in flash once for the files that read them, and a world's row read from there. */
#define WORLD_TABLES
#include "worlds.h"

s32 art_cold(u32 land, u32 k) {
    const u32 at = WORLD_ROW * land + k, w = world_art[at >> 1];
    return (s16)(at & 1 ? w >> 16 : w);
}
