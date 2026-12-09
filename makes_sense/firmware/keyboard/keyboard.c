#include "keyboard.h"

#include <math.h>
#include <string.h>

#include "model.h"
#include "symbols.h"

// Must match makes_sense/student/predict.py, which scores the same rules on the benchmark.
#define SKIP_AT 0.5f    // stay silent when "do nothing" after <c> is at least this likely
#define HOLD_AT 0.5f    // hold a message when <h> after <g> is at least this likely
#define PENALTY 2.0f    // what a wrong suggestion costs, in keystrokes (score.py)
#define LINE 256        // characters of the current line remembered
#define ROOM (KB_CONTEXT - KB_MAX_SUGGESTION - 2)  // the line's share of the window, leaving room to look ahead
#define OUTPUTS 4

// What is typed on the current line since Enter, and whether the keyboard knows it (a cursor key or a shortcut
// makes the text unknown until the next Enter).
static char line[LINE];
static uint16_t line_length;
static bool known = true, enabled = true;

// The engine holds <s> and the whole line, or the end of a longer line: `start` is the first character of the
// line it holds, and `fed` how many characters of the line it has read so far.
static uint16_t start, fed;
static bool starts_line;

static float letters[26];

// A suggestion being worked out (one model step per call of kb_work), or shown on screen.
typedef enum { IDLE, DECIDING, SHOWN } state_t;
static state_t state;
static uint8_t base;  // the engine's length before the <c> of a look-ahead
static char draft[KB_MAX_SUGGESTION + 1], best[KB_MAX_SUGGESTION + 1];
static uint8_t draft_length;
static float chance, best_value;
static bool tried;  // a suggestion was already worked out for the line as it is
static uint32_t last_key;

static bool holding;
static uint32_t held_at;

static kb_out_t outputs[OUTPUTS];
static uint8_t output_head, output_count;

static void emit(kb_out_kind_t kind, uint8_t count, const char *text) {
    if (output_count == OUTPUTS) return;  // cannot happen: at most three are queued at once
    kb_out_t *out = &outputs[(output_head + output_count++) % OUTPUTS];
    out->kind = kind, out->count = count;
    strncpy(out->text, text ? text : "", KB_MAX_SUGGESTION);
    out->text[KB_MAX_SUGGESTION] = 0;
}

bool kb_output(kb_out_t *out) {
    if (!output_count) return false;
    *out = outputs[output_head];
    output_head = (output_head + 1) % OUTPUTS, output_count--;
    return true;
}

static uint8_t symbol_of(char c) {
    return c >= 32 && c <= 126 ? KB_SYMBOL_OF[c - 32] : KB_UNK;
}

// Forget the line, and start a new one that is known (after Enter) or unknown (after a cursor move).
static void forget(bool now_known) {
    line_length = start = fed = 0;
    starts_line = true;
    known = now_known;
    state = IDLE;
    tried = false;
    memset(letters, 0, sizeof letters);
    ms_truncate(0);
}

bool kb_open(const uint8_t *packed_model) {
    if (!ms_open(packed_model)) return false;
    output_head = output_count = 0;
    holding = false;
    forget(true);
    return true;
}

void kb_enable(bool on) {
    enabled = on;
    if (!on) forget(false);
}

bool kb_enabled(void) {
    return enabled;
}

bool kb_showing(void) {
    return state == SHOWN;
}

bool kb_holding(void) {
    return holding;
}

void kb_light(float out[26]) {
    memcpy(out, letters, sizeof letters);
}

// Stop a look-ahead: the engine forgets the <c> and everything after it.
static void abandon(void) {
    if (state != DECIDING) return;  // a suggestion already shown is left for drop_shown()
    ms_truncate(base);
    state = IDLE;
}

// A suggestion on screen goes away: removed by the keyboard, or already replaced by what the user did.
static void drop_shown(bool remove) {
    if (state != SHOWN) return;
    if (remove) emit(KB_OUT_BACKSPACE, 1, 0);
    state = IDLE;
}

static void note_key(uint32_t now) {
    last_key = now;
    tried = false;
    holding = false;
}

static void append(const char *text, uint8_t count) {
    for (uint8_t i = 0; i < count && line_length < LINE; i++) line[line_length++] = text[i];
}

kb_verdict_t kb_key_char(char c, uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    abandon();
    drop_shown(false);  // the typed key replaces the selected suggestion on screen
    if (known) append(&c, 1);
    return KB_PASS;
}

kb_verdict_t kb_key_backspace(uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    abandon();
    if (state == SHOWN) {  // Backspace deletes the selected suggestion; the line is as it was
        state = IDLE;
        return KB_PASS;
    }
    if (!known || line_length == 0) {
        forget(false);  // it reached back into text the keyboard did not see typed
        return KB_PASS;
    }
    line_length--;
    if (fed > line_length) {
        fed = line_length;
        if (fed < start) {
            forget(false);
            return KB_PASS;
        }
        ms_truncate((starts_line ? 1 : 0) + fed - start);
    }
    return KB_PASS;
}

kb_verdict_t kb_key_tab(uint32_t now) {
    if (!enabled) return KB_PASS;
    if (state == SHOWN) {  // accept: the suggestion stays, the cursor goes to its end
        emit(KB_OUT_RIGHT, 1, 0);
        append(best, (uint8_t)strlen(best));
        state = IDLE;
        note_key(now);
        return KB_SWALLOW;
    }
    return kb_key_other(now);
}

// Feed every character not yet read, at once (Enter needs the line read before it can decide).
static void catch_up(void);

kb_verdict_t kb_key_enter(uint32_t now) {
    if (!enabled) return KB_PASS;
    abandon();
    drop_shown(true);
    bool again = holding && now - held_at < KB_HOLD_MS;
    holding = false;
    if (known && line_length && !again) {
        catch_up();
        float next[KB_SYMBOLS];
        uint8_t before = ms_length();
        ms_step(KB_GUARD, next);
        ms_truncate(before);
        if (expf(next[KB_HOLD]) >= HOLD_AT) {
            holding = true, held_at = now, last_key = now;
            return KB_SWALLOW;
        }
    }
    forget(true);
    last_key = now;
    return KB_PASS;
}

kb_verdict_t kb_key_other(uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    abandon();
    drop_shown(true);
    forget(false);
    return KB_PASS;
}

// Read one more character of the line; when the window is full, start it again at a word in the line's end.
static void feed_one(void) {
    float next[KB_SYMBOLS];
    if (ms_length() == 0 && starts_line) ms_step(KB_BOS, next);
    if (ms_length() >= ROOM) {
        uint16_t from = line_length > ROOM / 2 ? line_length - ROOM / 2 : 0;
        while (from > 0 && from < line_length && line[from - 1] != ' ') from++;
        start = fed = from, starts_line = false;
        ms_truncate(0);
        return;
    }
    ms_step(symbol_of(line[fed++]), next);
    if (fed == line_length) {
        for (uint8_t i = 0; i < 26; i++) letters[i] = expf(next[KB_FIRST_LETTER + i]);
    }
}

static void catch_up(void) {
    while (fed < line_length) feed_one();
}

// Whether a suggestion makes sense here: the line is known, and does not end a sentence (the student cannot
// know the capital that comes next).
static bool may_suggest(void) {
    if (!known || line_length == 0) return false;
    char last = line[line_length - 1];
    if (last == ' ') {
        int i = line_length - 2;
        while (i >= 0 && line[i] == ' ') i--;
        if (i < 0 || line[i] == '.' || line[i] == '?' || line[i] == '!') return false;
    }
    return last == ' ' || (last >= 'a' && last <= 'z') || (last >= 'A' && last <= 'Z');
}

// The symbols a suggestion may hold: letters, space, apostrophe and the marks the student writes.
static char char_of(uint8_t symbol) {
    if (symbol >= KB_FIRST_LETTER && symbol < KB_FIRST_LETTER + 26) return (char)('a' + symbol - KB_FIRST_LETTER);
    static const char MARKS[] = " '.,?!-";
    for (uint8_t i = 0; MARKS[i]; i++) {
        if (symbol == KB_SYMBOL_OF[MARKS[i] - 32]) return MARKS[i];
    }
    return 0;
}

static float lookahead[KB_SYMBOLS];  // the scores after the last symbol of a look-ahead

// Start working out a suggestion: read <c>; stay silent if "do nothing" is likely enough.
static void start_deciding(void) {
    base = ms_length();
    ms_step(KB_COMPLETE, lookahead);
    tried = true;
    if (expf(lookahead[KB_NOTHING]) >= SKIP_AT) {
        ms_truncate(base);
        return;
    }
    state = DECIDING;
    draft_length = 0, draft[0] = best[0] = 0;
    chance = 1, best_value = 0;
}

// Show the best prefix found, if any beat silence, and forget the look-ahead.
static void finish_deciding(void) {
    ms_truncate(base);
    state = IDLE;
    if (best[0]) {
        emit(KB_OUT_TEXT, 0, best);
        emit(KB_OUT_SELECT_BACK, (uint8_t)strlen(best), 0);
        state = SHOWN;
    }
}

// One step of working out a suggestion: extend the draft by its likeliest symbol and keep the prefix with the
// best expected keystrokes (score.py's rule: chance right times length less one, minus chance wrong times the
// penalty). Ends at a symbol a suggestion cannot hold (end of text among them) or the longest suggestion.
static void decide_step(void) {
    float total = 0, top = -1;
    uint8_t pick = 0;
    for (uint8_t s = 0; s < KB_SYMBOLS; s++) {
        if (s == KB_NOTHING) continue;
        float p = expf(lookahead[s]);
        total += p;
        if (p > top) top = p, pick = s;
    }
    char c = char_of(pick);
    if (!c || draft_length == KB_MAX_SUGGESTION) {
        finish_deciding();
        return;
    }
    chance *= top / total;
    draft[draft_length++] = c, draft[draft_length] = 0;
    float value = chance * (draft_length - 1) - (1 - chance) * PENALTY;
    if (value > best_value) best_value = value, memcpy(best, draft, draft_length + 1);
    ms_step(pick, lookahead);
}

void kb_work(uint32_t now) {
    if (!enabled || !known) return;
    if (state == DECIDING) {
        decide_step();
        return;
    }
    if (fed < line_length) {
        feed_one();
        return;
    }
    if (state == IDLE && !tried && !holding && now - last_key >= KB_PAUSE_MS && may_suggest()) start_deciding();
}
