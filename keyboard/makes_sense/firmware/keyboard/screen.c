#include "screen.h"

#include <string.h>

#include "line.h"
#include "message.h"

#define OUTPUTS 4

static kb_out_t outputs[OUTPUTS];
static uint8_t head, count;

void kb_screen_type(kb_out_kind_t kind, uint8_t times, const char *text) {
    if (count == OUTPUTS) return;  // cannot happen: at most three are queued at once
    kb_out_t *out = &outputs[(head + count++) % OUTPUTS];
    out->kind = kind, out->count = times;
    strncpy(out->text, text ? text : "", KB_MAX_TEXT);
    out->text[KB_MAX_TEXT] = 0;
}

bool kb_output(kb_out_t *out) {
    if (!count) return false;
    *out = outputs[head];
    head = (head + 1) % OUTPUTS, count--;
    return true;
}

void kb_screen_keep(const char *text) {
    for (; *text; text++) {
        kb_line_append(*text);
        kb_message_append(*text);
    }
}

void kb_screen_clear(void) {
    head = count = 0;
}
