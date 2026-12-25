// For tests on a computer, not part of the firmware: a stand-in for the model engine with scripted answers, so
// tests can check what the keyboard does with an answer, not what a trained model would answer. After the text
// read so far, the likeliest next symbol is:
//
//   "hel" -> l, "hell" -> o, "hello" -> end of text  (so "say hel" is completed to "say hello")
//   ". " or ", " -> h, then e, then l  (so a sentence is not started for the user, but ", " is followed by "hello")
//   "t" -> h, "th" -> e, "the" -> space              (so "the" is far likelier than any slip of it)
//   anything else -> e, at 0.6
//
// and every other symbol has probability 0.001.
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

void ms_cancel(void);

void ms_truncate(uint8_t keep) {
    ms_cancel();
    if (keep < length) length = keep;
}

static uint8_t letter(char c) {
    return KB_FIRST_LETTER + (c - 'a');
}

// Whether the symbols read end with `text`.
static bool ends_with(const char *text) {
    uint8_t n = (uint8_t)strlen(text);
    if (n > length) return false;
    for (uint8_t i = 0; i < n; i++) {
        if (read[length - n + i] != KB_SYMBOL_OF[text[i] - ' ']) return false;
    }
    return true;
}

// Whether the symbols read end with a full stop or a comma, a space, then `word`.
static bool after_mark(const char *word) {
    uint8_t n = (uint8_t)strlen(word);
    if (!ends_with(word) || length < n + 2 || read[length - n - 1] != KB_SYMBOL_OF[0]) return false;
    uint8_t mark = read[length - n - 2];
    return mark == KB_SYMBOL_OF['.' - ' '] || mark == KB_SYMBOL_OF[',' - ' '];
}

void ms_step(uint8_t symbol, float next[MS_SYMBOLS]) {
    read[length++] = symbol;
    for (uint8_t s = 0; s < MS_SYMBOLS; s++) next[s] = logf(0.001f);
    if (ends_with("hello")) {
        next[KB_EOS] = logf(0.99f);
    } else if (ends_with("hell")) {
        next[letter('o')] = logf(0.98f);
    } else if (ends_with("hel")) {
        next[letter('l')] = logf(0.98f);
    } else if (after_mark("")) {
        next[letter('h')] = logf(0.98f);
    } else if (after_mark("h")) {
        next[letter('e')] = logf(0.98f);
    } else if (after_mark("he")) {
        next[letter('l')] = logf(0.98f);
    } else if (ends_with("the")) {
        next[KB_SYMBOL_OF[0]] = logf(0.9f);
    } else if (ends_with("th")) {
        next[letter('e')] = logf(0.9f);
    } else if (ends_with("t")) {
        next[letter('h')] = logf(0.9f);
    } else {
        next[letter('e')] = logf(0.6f);
    }
}

// A step in pieces, as the engine takes it: three parts, the answer written by the last.
static float *pending_next;
static uint8_t pending_symbol, parts;
static bool busy;

void ms_begin(uint8_t symbol, float next[MS_SYMBOLS]) {
    pending_symbol = symbol, pending_next = next, parts = 0, busy = true;
    length++;
}

bool ms_part(void) {
    if (++parts < 3) return false;
    length--;
    busy = false;
    ms_step(pending_symbol, pending_next);
    return true;
}

bool ms_busy(void) {
    return busy;
}

void ms_cancel(void) {
    if (busy) length--, busy = false;
}
