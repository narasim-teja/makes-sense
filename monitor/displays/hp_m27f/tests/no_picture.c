/* The program without a picture (tiles/c/picture.h), in the worlds' place for tests/test_eco_program.py: it refuses SHOW, so
   nothing here is ever drawn. */
#include "picture.h"

u32 picture_there(void) { return 0; }
void picture_land(u32 land, u32 seed) { (void)land, (void)seed; }
void picture_forget(void) {}
void picture_step(void) {}
void picture_reset(void) {}
void picture_glyphs(void) {}
void picture_again(void) {}
void picture_moment(const struct picture_moment *m) { (void)m; }
void picture_palette(void) {}
void picture_open(void) {}
void picture_cells(u32 first, u32 end) { (void)first, (void)end; }
u32 picture_hash(u32 cell) { (void)cell; return 0; }
