/* This computer's build of c/eco_net.c for tests/test_chip_start.py: reads the blob, then for each "biome seed ms" on stdin makes that
   world and prints a line: its step count, the seed of the world asked for next at ms, its land and its state, in words. */
#include <stdio.h>
#include "blob_file.h"
#include "eco_net.h"

int main(int argc, char **argv) {
    unsigned land, seed, ms;
    if (argc != 2 || !blob_from(argv[1])) return 2;
    while (scanf("%u %u %u", &land, &seed, &ms) == 3) {
        WORLD(ECO_W_RUNNING) = 1, WORLD(ECO_W_DISPLAY) = 0xB1B10005u; /* the program's and the display's: a new world keeps them */
        eco_new(land, seed);
        if (WORLD(ECO_W_RUNNING) != 1 || WORLD(ECO_W_DISPLAY) != 0xB1B10005u) return 3;
        printf("%u %u ", WORLD(ECO_W_T), eco_next_seed(ms));
        for (u32 k = 0; k < ECO_LAND_WORDS + ECO_STATE_WORDS; k++) printf("%u ", WORLD(ECO_HEAD_WORDS + k));
        printf("\n");
    }
    return 0;
}
