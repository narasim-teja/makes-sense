// For tests on a computer, not part of the firmware: a stand-in for the model engine with scripted answers, so
// tests can check what the keyboard does with an answer, not what a trained model would answer.
//
//   after <c>: the rest of "hello" if the text read ends in "hel", else "do nothing";
//   after <g>: hold if the text read holds a digit, else send;
//   after anything else: "e" is the likeliest letter.
#include <math.h>
#include <string.h>

#include "model.h"
#include "symbols.h"

static uint8_t read[MS_CONTEXT];
static uint8_t length;

bool ms_open(const uint8_t *packed) {
    (void)packed;
    length = 0;
    return true;
}

uint8_t ms_length(void) {
    return length;
}

void ms_truncate(uint8_t keep) {
    if (keep < length) length = keep;
}

static uint8_t letter(char c) {
    return KB_FIRST_LETTER + (c - 'a');
}

// The index of the last <c> read, or -1.
static int last_complete(void) {
    for (int i = length - 1; i >= 0; i--) {
        if (read[i] == KB_COMPLETE) return i;
    }
    return -1;
}

void ms_step(uint8_t symbol, float next[MS_SYMBOLS]) {
    read[length++] = symbol;
    for (uint8_t s = 0; s < MS_SYMBOLS; s++) next[s] = logf(0.001f);
    int c = last_complete();
    if (symbol == KB_GUARD) {
        bool digit = false;
        for (uint8_t i = 0; i < length; i++) digit |= read[i] == KB_SYMBOL_OF['0' - 32];
        next[KB_HOLD] = logf(digit ? 0.9f : 0.1f);
        next[KB_NOTHING] = logf(digit ? 0.1f : 0.9f);
    } else if (c >= 3 && read[c - 3] == letter('h') && read[c - 2] == letter('e') && read[c - 1] == letter('l')) {
        // Spell "lo", then end.
        static const char REST[] = "lo";
        int at = length - 1 - c;
        next[at < 2 ? letter(REST[at]) : KB_SYMBOL_OF[0]] = logf(0.98f);  // after "lo", a space: stop below
        if (at >= 2) next[2] = logf(0.99f);                               // the end-of-text symbol
    } else if (c >= 0) {
        next[KB_NOTHING] = logf(0.95f);
    } else {
        next[letter('e')] = logf(0.6f);
    }
}
