// For tests on a computer, not part of the firmware: run the engine on a packed model and print, for each
// symbol read, the log-probability of every next symbol on one line.
//
//   cc -O2 -I../engine -o model_check ../engine/model.c model_check.c -lm
//   ./model_check model.bin 1 20 31 ...
#include <stdio.h>
#include <stdlib.h>

#include "model.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <packed model> <symbol>...\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    static uint8_t packed[1 << 17];
    size_t size = fread(packed, 1, sizeof packed, f);
    fclose(f);
    if (size == sizeof packed || !ms_open(packed)) {
        fprintf(stderr, "cannot run %s\n", argv[1]);
        return 1;
    }
    float next[MS_SYMBOLS];
    for (int a = 2; a < argc; a++) {
        ms_step((uint8_t)atoi(argv[a]), next);
        for (int s = 0; s < MS_SYMBOLS; s++) printf(s ? " %.6f" : "%.6f", next[s]);
        printf("\n");
    }
    return 0;
}
