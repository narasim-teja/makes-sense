/* In the place of a monitor's firmware and of the computer beside it: it starts a land, calls the tick as time passes, presses a button
   for each step, and writes the panel's px to a file.

   main BLOB LAND BUTTONS PIXELS     prints the state's hash and the ms the picture is of */
#include <stdio.h>
#include <stdlib.h>
#include "blob_file.h"
#include "chip.h"
#include "example.h"
#include "program.h"

enum { PASS_MS = 8, SETTLED_MS = 2000 };

static u32 ask(u32 op, u32 argument) {
    example_answer[0] = example_answer[1] = 0;
    program_request(op | argument << 8);
    if (example_answer[0] == REFUSED) fprintf(stderr, "request %u %u was refused\n", op, argument), exit(3);
    return example_answer[0];
}

int main(int argc, char **argv) {
    static u8 rgb[3 * LANDSCAPE_W * LANDSCAPE_H];
    if (argc != 5) return 1;
    if (!blob_from(argv[1])) return perror(argv[1]), 1;

    program_forget();
    ask(ECO_OP_START, (u32)atoi(argv[2]));
    ask(ECO_OP_RUN, 1);
    ask(ECO_OP_SHOW, 1);
    for (const char *button = argv[3]; *button; button++) {
        ask(ECO_OP_BUTTON, (u32)(*button - '0'));
        const u32 steps = ask(ECO_OP_READ, ECO_R_STEPS);
        while (ask(ECO_OP_READ, ECO_R_STEPS) == steps) example_ms += PASS_MS, program_tick();
    }

    /* The world held still until nothing moves in it, and the screen given back and taken again: the picture is then of the state alone
       and owes nothing to the frames before, so it can be compared with the rule's (tiles/tests/test_example.py). */
    ask(ECO_OP_RUN, 0);
    ask(ECO_OP_SHOW, 0);
    ask(ECO_OP_SHOW, 1);
    example_ms += SETTLED_MS;
    program_tick();

    FILE *f = fopen(argv[4], "wb");
    if (!f || !example_picture(rgb) || !fwrite(rgb, sizeof rgb, 1, f) || fclose(f)) return 2;
    printf("%u %u\n", ask(ECO_OP_HASH, 0), example_ms);
    return 0;
}
