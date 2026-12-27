/* This computer's build of c/eco_net.c for tests/test_chip_net.py: reads the blob, starts land k, runs a step for each button given
   (a digit) and prints the state after it, a line of words. */
#include <stdio.h>
#include <stdlib.h>
#include "blob_file.h"
#include "eco_net.h"

int main(int argc, char **argv) {
    if (argc != 4 || !blob_from(argv[1])) return 2;
    eco_start((u32)atoi(argv[2]));
    for (const char *button = argv[3]; *button; button++) {
        WORLD(ECO_W_ACTION) = (u32)(*button - '0');
        for (u32 stage = 0; !eco_stage(stage); stage++) {}
        for (u32 k = 0; k < ECO_STATE_WORDS; k++) printf("%u ", ((u32 *)GRAM(ECO_GLOB_AT))[k]);
        printf("\n");
    }
    return 0;
}
