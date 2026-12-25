#include "view.h"

#include "chars.h"
#include "model.h"
#include "ms_math.h"
#include "symbols.h"

// The engine holds <s> if `has_bos`, then text[from, to) with a run of spaces read as one space (the tokenizer folds
// them), and, when `have_next`, the scores after the last of them are in `next`.
static const char *held_text;
static bool has_bos, have_next;
static uint16_t from, to;
static float next[KB_SYMBOLS], ahead[KB_SYMBOLS];

static kb_step_t step;     // what the step in progress is for
static uint16_t undo_to;   // `to` before a read in progress
static bool undo_nothing;  // a cancelled read leaves nothing to go back to: hold nothing

uint16_t kb_view_symbols(const char *text, uint16_t start, uint16_t end) {
    uint16_t n = 0;
    for (uint16_t i = start; i < end; i++) n += !(text[i] == ' ' && i > start && text[i - 1] == ' ');
    return n;
}

static uint8_t held(void) {
    return (uint8_t)((has_bos ? 1 : 0) + kb_view_symbols(held_text, from, to));
}

void kb_view_clear(void) {
    ms_truncate(0);
    has_bos = have_next = false;
    from = to = 0;
}

void kb_view_cut(uint16_t end) {
    if (to <= end) return;
    if (from > end) {
        kb_view_clear();
        return;
    }
    to = end;
    ms_truncate(held());
    have_next = false;
}

uint16_t kb_view_end(void) {
    return to;
}

const float *kb_view_next(void) {
    return have_next ? next : 0;
}

static void read_symbol(uint8_t symbol) {
    ms_begin(symbol, next);
    step = KB_STEP_READ;
}

bool kb_view_reach(const char *text, bool bos, uint16_t start, uint16_t end) {
    held_text = text;
    bool same = has_bos == bos && from == start;
    if (ms_length() && !(same && to <= end)) {
        if (same) {
            kb_view_cut(end);
        } else {
            kb_view_clear();
        }
    }
    undo_nothing = false;
    if (!ms_length()) {
        has_bos = bos, from = to = start;
        if (bos) {
            undo_to = to;
            read_symbol(KB_BOS);
            return false;
        }
    }
    undo_to = to;
    while (to < end) {
        char c = text[to++];
        if (c == ' ' && to - 1 > from && text[to - 2] == ' ') continue;
        read_symbol(kb_symbol_of(c));
        return false;
    }
    if (!have_next && ms_length()) {  // the scores after the last symbol were lost: read it again
        uint8_t last = to > from ? kb_symbol_of(text[to - 1]) : KB_BOS;
        ms_truncate(ms_length() - 1);
        undo_nothing = true;
        read_symbol(last);
        return false;
    }
    return true;
}

void kb_view_look(uint8_t symbol) {
    ms_begin(symbol, ahead);
    step = KB_STEP_LOOK;
}

const float *kb_view_ahead(void) {
    return ahead;
}

void kb_view_look_back(uint8_t depth) {
    ms_truncate(held() + depth);
}

bool kb_view_busy(void) {
    return ms_busy();
}

kb_step_t kb_view_work(void) {
    if (!ms_part()) return KB_STEP_NONE;
    if (step == KB_STEP_READ) have_next = true;
    return step;
}

kb_step_t kb_view_cancel(void) {
    ms_cancel();
    if (step == KB_STEP_READ) {
        if (undo_nothing) {
            kb_view_clear();
        } else {
            to = undo_to;
        }
    }
    return step;
}

float kb_likelihood(float logp) {  // one copy of ms_exp: nothing here is called often enough to inline it
    return ms_exp(logp);
}
