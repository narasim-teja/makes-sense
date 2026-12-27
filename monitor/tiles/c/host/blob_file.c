#include <stdio.h>
#include "chip.h"
#include "memory.h"
#include "blob_file.h"

int blob_from(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    const size_t n = fread(host_blob, 1, HOST_BLOB, f);
    const int whole = n > 0 && fgetc(f) == EOF;
    fclose(f);
    return whole;
}
