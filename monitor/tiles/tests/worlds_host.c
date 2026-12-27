/* This computer's build of the worlds' picture (c/worlds.c and the files beside it) for tests/test_chip_worlds.py. Reads the blob, then
   commands on stdin, numbers apart by spaces:
     L land seed, the ground's words      a world's scenery (picture_land), no animal yet (picture_forget)
     S t, the state's words               a step is done (picture_step); prints W and each walker's x v depth how
     A, each walker's x v depth how       the walkers as given, in place of a step's
     F t flicker phase inks, the sprouted a frame: with inks 1 every cell's (I and H rows of W numbers), then what it writes:
                                          P entry r g b, G code bytes..., C cell code group; then N and the sprites
     R                                    an empty display (picture_reset, picture_glyphs)
     X                                    every cell drawn again in the next frame (picture_again)
   The display persists across frames, as on the chip. Built with every signed overflow an error. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "blob_file.h"
#include "worlds.c"

void canvas_palette(u32 e, u32 r, u32 g, u32 b) { printf("P %u %u %u %u\n", e, r, g, b); }
void canvas_glyph(u32 code, const u8 *bytes) {
    printf("G %u", code);
    for (u32 i = 0; i < LANDSCAPE_GLYPH_BYTES; i++) printf(" %u", bytes[i]);
    printf("\n");
}
void canvas_cell(u32 c, u32 code, u32 group) { printf("C %u %u %u\n", c, code, group); }

static int number(void) {
    long long n;
    if (scanf("%lld", &n) != 1) exit(3);
    return (int)(u32)n;
}
static void walkers(void) {
    printf("W");
    for (u32 k = 0; k < ECO_SLOTS; k++) printf(" %d %d %u %u", WALKERS[k].x, WALKERS[k].v, WALKERS[k].depth, WALKERS[k].how);
    printf("\n");
}

int main(int argc, char **argv) {
    static u16 sprouted[ECO_COLS];
    if (argc != 2 || !blob_from(argv[1])) return 2;
    memset(host_ram, 0xA5, sizeof host_ram); /* as a chip's RAM may be */
    char op;
    while (scanf(" %c", &op) == 1) {
        if (op == 'L') {
            WORLD(ECO_W_LAND) = (u32)number(), WORLD(ECO_W_SEED) = (u32)number();
            for (u32 c = 0; c < ECO_COLS; c++) GROUND(c) = number();
            picture_land(WORLD(ECO_W_LAND), WORLD(ECO_W_SEED));
            picture_forget();
        } else if (op == 'S') {
            WORLD(ECO_W_T) = (u32)number();
            for (u32 k = 0; k < ECO_STATE_WORDS; k++) ((u32 *)GRAM(ECO_GLOB_AT))[k] = (u32)number();
            picture_step();
            walkers();
        } else if (op == 'A') {
            for (u32 k = 0; k < ECO_SLOTS; k++) {
                struct walker *w = &WALKERS[k];
                w->x = (s16)number(), w->v = (s16)number(), w->depth = (u8)number(), w->how = (u8)number();
            }
        } else if (op == 'R') {
            picture_reset();
            picture_glyphs();
        } else if (op == 'X') {
            picture_again();
        } else if (op == 'F') {
            struct picture_moment m = {WORLD(ECO_W_LAND), WORLD(ECO_W_SEED), 0, 0, 0, sprouted};
            m.t = (u32)number(), m.flicker = (u32)number(), m.phase = number();
            const int inks = number();
            for (u32 c = 0; c < ECO_COLS; c++) sprouted[c] = (u16)number();
            WORLD(ECO_W_T) = m.t;
            picture_moment(&m);
            for (s32 row = 0; inks && row < SV(ROWS); row++) {
                static u8 all[LANDSCAPE_CH][LANDSCAPE_W];
                for (s32 col = 0; col < SV(COLS); col++) {
                    struct world_cell one = {SV(CW) * col, SV(CH) * row, {0}};
                    front_cell(&view, &one);
                    back_cell(&view, &one);
                    for (s32 j = 0; j < SV(CH); j++) memcpy(&all[j][SV(CW) * col], &one.ink[SV(CW) * j], LANDSCAPE_CW);
                }
                if (!row) printf("I\n");
                for (s32 j = 0; j < SV(CH); j++) {
                    for (s32 x = 0; x < W; x++) printf("%u ", all[j][x]);
                    printf("\n");
                }
            }
            picture_palette();
            picture_open();
            for (u32 c = 0; c < LANDSCAPE_CELLS; c += LANDSCAPE_SLICE) picture_cells(c, c + LANDSCAPE_SLICE);
            printf("N");
            for (u32 k = 0; k < view.nsprites; k++) {
                const struct landscape_sprite *e = &view.sprites[k];
                printf(" %d %d %u %u %u %u", e->x0, e->y0, e->first, e->lane, e->flip, e->inks);
            }
            printf("\n");
        } else return 4;
    }
    return 0;
}
