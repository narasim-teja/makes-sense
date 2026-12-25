#include "fix.h"

#include <string.h>

#include "chars.h"
#include "keyboard.h"
#include "line.h"
#include "message.h"
#include "rules.h"
#include "screen.h"
#include "symbols.h"
#include "view.h"
#include "words.h"

#define OPTIONS (KB_MAX_CANDIDATES + 1)  // the typed word, then its candidates
// The model reads each option after the text before the typed word, in the room Student.fix_candidates leaves for the
// longest of them.
#define ROOM(longest) (KB_CONTEXT - 2 - (longest))

// The word being weighed: as typed; the options, the typed word in lower case first and then the candidates in order;
// the log-probability of each with the space after it; and the walk that reads them sharing prefixes.
typedef enum { NONE, LOOK, SCAN, READ, SCORE } phase_t;
static phase_t phase;
static char typed[KB_MAX_WORD + 1], options[OPTIONS][KB_MAX_WORD + 1];
static uint8_t typed_length, option_length[OPTIONS], option_count, order[OPTIONS], walk, depth;
static float option_logp[OPTIONS];
static uint16_t word_start;  // where the typed word starts in the line's text
static uint32_t started;

// What was decided for it: the option that won (the typed word itself when it is kept), its share of the posterior,
// and whether it is a fix.
static uint8_t decided;
static float decided_share;
static bool decided_fix;

static bool early;            // the word being weighed is still being typed
static bool ready;            // it was decided before its space came
static bool due;              // that space came, and the decision waits for it to reach the screen
static uint16_t early_end;    // the line's typed_length and edits it was weighed for
static uint32_t early_edits;

static bool fits(uint16_t end) {
    return early_end == end && early_edits == kb_line->edits;
}

bool kb_fix_fits(void) {
    return fits(kb_line->typed_length);
}

bool kb_fix_busy(void) {
    return phase != NONE;
}

static void finish(void) {
    phase = NONE;
    early = false;
}

void kb_fix_stop(void) {
    if (phase == NONE) return;
    kb_view_look_back(0);
    finish();
}

void kb_fix_clear(void) {
    kb_fix_stop();
    ready = due = false;
}

// --- The options.

static bool touches(char a, char b) {  // two letters' keys are next to each other
    return a >= 'a' && a <= 'z' && b >= 'a' && b <= 'z' && (KB_NEIGHBOURS[a - 'a'] >> (b - 'a') & 1);
}

// edits.edit_kind: the slip that turns `meant` into the typed word, or KB_EDIT_KINDS when no single one does.
static uint8_t edit_kind(const char *meant, uint8_t m) {
    const char *low = options[0];
    uint8_t t = option_length[0], at = 0, shorter = m < t ? m : t;
    while (at < shorter && meant[at] == low[at]) at++;
    if (t == m && at < m) {
        if (!memcmp(low + at + 1, meant + at + 1, m - at - 1)) {
            return touches(meant[at], low[at]) ? KB_NEAR_KEY : KB_FAR_KEY;
        }
        if (at + 1 < m && low[at] == meant[at + 1] && low[at + 1] == meant[at] &&
            !memcmp(low + at + 2, meant + at + 2, m - at - 2)) {
            return KB_SWAPPED;
        }
    }
    if (t + 1 == m && !memcmp(low + at, meant + at + 1, t - at)) return KB_MISSING;
    if (t == m + 1 && !memcmp(low + at + 1, meant + at, m - at)) {
        char extra = low[at];
        if (at && extra == low[at - 1]) return KB_DOUBLED;
        bool near = (at && touches(low[at - 1], extra)) || (at + 1 < t && touches(low[at + 1], extra));
        return near ? KB_EXTRA_NEAR : KB_EXTRA_FAR;
    }
    return KB_EDIT_KINDS;
}

// A listed word from the scan: kept, in order, when it shares the typed word's first letter, is one edit away and
// is at least KB_MIN_FIX_LETTERS long.
static void consider(const char *word, uint8_t length) {
    if (length < KB_MIN_FIX_LETTERS || word[0] != options[0][0]) return;
    if (edit_kind(word, length) == KB_EDIT_KINDS) return;
    if (option_count == OPTIONS) return;
    uint8_t at = option_count++;
    while (at > 1 && kb_words_compare(options[at - 1], option_length[at - 1], word, length) > 0) {
        memcpy(options[at], options[at - 1], option_length[at - 1]);
        option_length[at] = option_length[at - 1];
        at--;
    }
    memcpy(options[at], word, length);
    option_length[at] = length;
}

// The typed word: listed, or not all letters, needs no fix; otherwise its candidates are looked for.
static void look(void) {
    uint8_t space = early ? 0 : 1;
    uint16_t end = kb_line->typed_length - space, from = end;
    while (from > 0 && kb_line->typed[from - 1] != ' ') from--;
    phase = NONE;
    if (end - from > KB_MAX_WORD + 1) return;  // no listed word is one edit from it
    typed_length = (uint8_t)(end - from);
    for (uint8_t i = 0; i < typed_length; i++) {
        char c = typed[i] = kb_line->typed[from + i];
        if (!kb_in_word(c) || c == '\'') return;
        options[0][i] = kb_lower(c);
    }
    option_length[0] = typed_length;
    if (kb_words_has(options[0], typed_length)) return;
    word_start = kb_line->text_length - space - typed_length;
    kb_words_scan_start(options[0][0]);
    option_count = 1;
    phase = SCAN;
}

static void scan(void) {
    if (!kb_words_scan(consider)) return;
    if (option_count == 1) {
        finish();
    } else {
        phase = READ;
    }
}

// --- Weighing them.

// Bring the engine to the text before the typed word, and credit each option with its first letter.
static void read_before(void) {
    uint8_t longest = 0;
    for (uint8_t i = 0; i < option_count; i++) longest = option_length[i] > longest ? option_length[i] : longest;
    if (!kb_line_read(word_start, ROOM(longest))) return;
    const float *next = kb_view_next();
    if (!next) {
        finish();
        return;
    }
    for (uint8_t i = 0; i < option_count; i++) {
        uint8_t at = i;
        for (; at > 0; at--) {
            uint8_t before = order[at - 1];
            if (kb_words_compare(options[before], option_length[before], options[i], option_length[i]) < 0) break;
            order[at] = before;
        }
        order[at] = i;
        option_logp[i] = next[kb_symbol_of(options[i][0])];
    }
    walk = depth = 0;
    phase = SCORE;
}

static uint8_t shared(uint8_t a, uint8_t b) {
    uint8_t n = 0;
    while (n < option_length[a] && n < option_length[b] && options[a][n] == options[b][n]) n++;
    return n;
}

static void recase(char *word, uint8_t length) {
    bool all_capitals = typed_length > 1;
    for (uint8_t i = 0; i < typed_length; i++) all_capitals &= kb_is_capital(typed[i]);
    for (uint8_t i = 0; i < length; i++) {
        if ((all_capitals || (i == 0 && kb_is_capital(typed[0]))) && word[i] >= 'a' && word[i] <= 'z') {
            word[i] = (char)(word[i] - 'a' + 'A');
        }
    }
}

// Replace the typed word and its space, on screen and in the line, with the decided word in the typed capitals.
static void fix(void) {
    char fixed[KB_MAX_TEXT + 1];
    uint8_t length = option_length[decided];
    memcpy(fixed, options[decided], length);
    recase(fixed, length);
    fixed[length] = ' ', fixed[length + 1] = 0;
    kb_screen_type(KB_OUT_BACKSPACE, typed_length + 1, 0);
    kb_screen_type(KB_OUT_TEXT, 0, fixed);
    kb_line_drop(typed_length + 1);
    kb_message_drop(typed_length + 1);  // the word and its space end the run too: typed after any move, and kept
    kb_screen_keep(fixed);
}

// Report the decision, `took` ms after its space, and carry it out. True when it is a fix.
static bool conclude(int32_t took) {
    char trace[2 * (KB_MAX_WORD + 1) + 2];  // typed>decided
    memcpy(trace, typed, typed_length);
    trace[typed_length] = '>';
    memcpy(trace + typed_length + 1, options[decided], option_length[decided]);
    trace[typed_length + 1 + option_length[decided]] = 0;
    kb_trace(decided_fix ? "fix" : "keep", trace, (int32_t)(100 * decided_share), took);
    if (decided_fix) fix();
    return decided_fix;
}

// choose_fix: keeping weighs in KB_KEEP_WEIGHT, a candidate the weight of its kind of slip; the best one is the fix
// when it holds at least KB_FIX_AT of the posterior. True when that changed the line.
static bool decide(uint32_t now) {
    float scores[OPTIONS], top = option_logp[0] + KB_KEEP_WEIGHT, total = 0;
    decided = 0;
    scores[0] = top;
    for (uint8_t i = 1; i < option_count; i++) {
        scores[i] = option_logp[i] + KB_SLIP_WEIGHT[edit_kind(options[i], option_length[i])];
        if (scores[i] > top) top = scores[i], decided = i;
    }
    for (uint8_t i = 0; i < option_count; i++) total += kb_likelihood(scores[i] - top);
    decided_share = 1 / total;
    decided_fix = decided && decided_share >= KB_FIX_AT;
    ready = early;
    kb_fix_stop();
    return !ready && conclude((int32_t)(now - started));
}

// One step of reading the options in order, each prefix once: read the next letter of the option in hand. Then
// kb_fix_stepped credits every option that starts with what is read with the probability of its next letter (or of
// the space after it).
static bool score(uint32_t now) {
    uint8_t w = order[walk];
    if (depth == option_length[w]) {
        if (++walk == option_count) return decide(now);
        uint8_t v = order[walk];
        depth = shared(w, v);
        kb_view_look_back(depth);
        w = v;
    }
    kb_view_look(kb_symbol_of(options[w][depth++]));
    return false;
}

void kb_fix_stepped(void) {
    const char *read = options[order[walk]];
    const float *ahead = kb_view_ahead();
    for (uint8_t i = 0; i < option_count; i++) {
        if (option_length[i] < depth || memcmp(options[i], read, depth)) continue;
        option_logp[i] += ahead[kb_symbol_of(option_length[i] > depth ? options[i][depth] : ' ')];
    }
}

void kb_fix_step_cancelled(void) {
    depth--;
}

bool kb_fix_work(uint32_t now) {
    switch (phase) {
        case NONE:
            return false;
        case LOOK:
            look();
            return false;
        case SCAN:
            scan();
            return false;
        case READ:
            read_before();
            return false;
        case SCORE:
            return score(now);
    }
    return false;
}

// --- Before the space, and at it.

bool kb_fix_start_early(uint32_t now) {
    uint16_t end = kb_line->typed_length;
    if (!end || !kb_in_word(kb_line->typed[end - 1]) || kb_line->typed[end - 1] == '\'' || fits(end)) return false;
    early_end = end, early_edits = kb_line->edits, ready = false;
    early = true;
    started = now;
    look();
    if (phase == NONE) early = false;  // a listed word, or none to weigh: the space finds that at once
    return true;
}

void kb_fix_start(uint32_t now) {
    bool goes_on = fits(kb_line->typed_length - 1);  // not once a full line was shortened: its places have moved
    if (goes_on && ready) {
        ready = false;
        due = true;  // not here: the space reaches the screen after what this key types
        return;
    }
    if (goes_on && early) {
        early = false;  // partly weighed: it finishes as the fix, timed from its space
    } else {
        kb_fix_stop();
        phase = LOOK;
    }
    started = now;
}

bool kb_fix_land(void) {
    if (!due) return false;
    due = false;
    return conclude(0);
}
