#include "keyboard.h"

#include <math.h>
#include <string.h>

#include "guard.h"
#include "model.h"
#include "symbols.h"
#include "words.h"

// The windows the model reads, as predict.py cuts them with rows.window: a suggestion looks ahead from the line in
// the room Student.rollout leaves, and a fix reads each word after the text before the typed one in the room
// Student.fix_candidates leaves for the longest word.
#define ROLL_ROOM (KB_CONTEXT - 1 - KB_MAX_ANSWER)
#define FIX_ROOM(longest) (KB_CONTEXT - 2 - (longest))
#define LINE 512        // characters of the current line remembered; a longer line keeps its last half
#define OUTPUTS 4
#define SCAN_BLOCKS 2   // blocks of the word list read per call of kb_work while looking for candidates
#define OPTIONS (KB_MAX_CANDIDATES + 1)  // the typed word, then its candidates

// What is typed on the current line since Enter: `line` as typed (the guard reads it), `text` without '<' and
// '>' (the model reads it, as rows.window drops them). `known` is false once a cursor key or a shortcut has made
// the text unknown, until the next Enter; `cut` is true once the line has outgrown LINE and lost its start.
static char line[LINE], text[LINE];
static uint16_t line_length, text_length;
static bool known = true, enabled = true, cut;

// What the engine holds: <s> if `view_bos`, then text[view_start, view_end) with a run of spaces read as one space
// (the tokenizer folds them), and, when `have_next`, the scores after the last of them in `next`.
static bool view_bos, have_next;
static uint16_t view_start, view_end;
static float next[KB_SYMBOLS], ahead[KB_SYMBOLS];  // `ahead`: the scores during a look-ahead past the view
static float letters[26];

// The job in hand: a fix or a suggestion being worked out (one model step per call of kb_work), or a suggestion
// shown on screen.
typedef enum { IDLE, FIXING, ROLLING, SHOWN } job_t;
static job_t job;
static uint8_t base;  // the engine's length when a look-ahead started
static bool tried;    // a suggestion was already worked out for the line as it is
static uint32_t last_key;

// A suggestion: the greedy continuation so far, its chance, and the best prefix found.
static char draft[KB_MAX_ANSWER + 1], best[KB_MAX_ANSWER + 1];
static uint8_t draft_length;
static float chance, best_value;

// A fix: the word as typed; the options, the typed word in lower case first and then the candidates in order; the
// log-probability of each with the space after it; and the walk that reads them sharing prefixes.
typedef enum { FIX_LOOK, FIX_SCAN, FIX_READ, FIX_SCORE } fix_phase_t;
static fix_phase_t phase;
static char typed[KB_MAX_WORD + 1], options[OPTIONS][KB_MAX_WORD + 1];
static uint8_t typed_length, option_length[OPTIONS], option_count, order[OPTIONS], walk, depth;
static float option_logp[OPTIONS];
static uint16_t word_start, scan_block, scan_end;  // word_start: where the typed word starts in `text`

static bool holding;
static uint32_t held_at;

static kb_out_t outputs[OUTPUTS];
static uint8_t output_head, output_count;

static void emit(kb_out_kind_t kind, uint8_t count, const char *out_text) {
    if (output_count == OUTPUTS) return;  // cannot happen: at most three are queued at once
    kb_out_t *out = &outputs[(output_head + output_count++) % OUTPUTS];
    out->kind = kind, out->count = count;
    strncpy(out->text, out_text ? out_text : "", KB_MAX_TEXT);
    out->text[KB_MAX_TEXT] = 0;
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

// --- The engine's view of the line.

// The tokens of text[from, to): a space right after a space is folded into it.
static uint8_t tokens(uint16_t from, uint16_t to) {
    uint8_t n = 0;
    for (uint16_t i = from; i < to; i++) n += !(text[i] == ' ' && i > from && text[i - 1] == ' ');
    return n;
}

static uint8_t held(void) {
    return (view_bos ? 1 : 0) + tokens(view_start, view_end);
}

static void hold_nothing(void) {
    ms_truncate(0);
    view_bos = have_next = false;
    view_start = view_end = 0;
}

// rows.window of text[0, end) in `room` symbols: <s> and all of it, all of it when it fills the room exactly, or
// its last `room` characters from the first word that starts among them.
static void window_of(uint16_t end, uint8_t room, bool *bos, uint16_t *start) {
    *bos = !cut && end + 1 <= room;
    *start = 0;
    if (end <= room) return;
    *start = end - room;
    for (uint16_t i = end - room; i < end; i++) {
        if (text[i] == ' ') {
            *start = i + 1;
            break;
        }
    }
}

static void read_symbol(uint8_t symbol) {
    ms_step(symbol, next);
    have_next = true;
    if (view_end == text_length && text_length) {
        for (uint8_t i = 0; i < 26; i++) letters[i] = expf(next[KB_FIRST_LETTER + i]);
    }
}

// One step toward the engine holding the window [<s>] text[start, end) with the scores after it. True when it
// already does, and no step was taken.
static bool reach(bool bos, uint16_t start, uint16_t end) {
    bool same = view_bos == bos && view_start == start;
    if (ms_length() && !(same && view_end <= end)) {
        if (same) {
            view_end = end;
            ms_truncate(held());
            have_next = false;
        } else {
            hold_nothing();
        }
    }
    if (!ms_length()) {
        view_bos = bos, view_start = view_end = start;
        if (bos) {
            read_symbol(KB_BOS);
            return false;
        }
    }
    while (view_end < end) {
        char c = text[view_end++];
        if (c == ' ' && view_end - 1 > view_start && text[view_end - 2] == ' ') continue;
        read_symbol(symbol_of(c));
        return false;
    }
    if (!have_next && ms_length()) {  // the scores after the last symbol were lost: read it again
        uint8_t last = view_end > view_start ? symbol_of(text[view_end - 1]) : KB_BOS;
        ms_truncate(ms_length() - 1);
        read_symbol(last);
        return false;
    }
    return true;
}

// Let the engine hold nothing past text[end].
static void drop_after(uint16_t end) {
    if (view_end <= end) return;
    if (view_start > end) {
        hold_nothing();
        return;
    }
    view_end = end;
    ms_truncate(held());
    have_next = false;
}

// --- The line.

// Keep the line's last half when it is full; the engine forgets its view.
static void shorten(void) {
    uint16_t drop = LINE / 2, drop_text = 0;
    for (uint16_t i = 0; i < drop; i++) drop_text += line[i] != '<' && line[i] != '>';
    memmove(line, line + drop, line_length - drop);
    memmove(text, text + drop_text, text_length - drop_text);
    line_length -= drop, text_length -= drop_text;
    cut = true;
    hold_nothing();
}

static void append(char c) {
    if (line_length == LINE) shorten();
    line[line_length++] = c;
    if (c != '<' && c != '>') text[text_length++] = c;
}

// Forget the line, and start a new one that is known (after Enter) or unknown (after a cursor move).
static void forget(bool now_known) {
    line_length = text_length = 0;
    cut = false;
    known = now_known;
    job = IDLE;
    tried = false;
    memset(letters, 0, sizeof letters);
    hold_nothing();
}

bool kb_open(const uint8_t *packed_model, const uint8_t *packed_words, const uint8_t *packed_guard) {
    if (!ms_open(packed_model) || !kb_words_open(packed_words) || !kb_guard_open(packed_guard)) return false;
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
    return job == SHOWN;
}

bool kb_holding(void) {
    return holding;
}

void kb_light(float out[26]) {
    memcpy(out, letters, sizeof letters);
}

// --- Keys.

// Stop a fix or a suggestion being worked out: the engine forgets any look-ahead.
static void abandon(void) {
    if (job != FIXING && job != ROLLING) return;  // a suggestion already shown is left for drop_shown()
    ms_truncate(held());
    job = IDLE;
}

// A suggestion on screen goes away: removed by the keyboard, or already replaced by what the user did.
static void drop_shown(bool remove) {
    if (job != SHOWN) return;
    if (remove) emit(KB_OUT_BACKSPACE, 1, 0);
    job = IDLE;
}

static void note_key(uint32_t now) {
    last_key = now;
    tried = false;
    holding = false;
    abandon();
}

kb_verdict_t kb_key_char(char c, uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    drop_shown(false);  // the typed key replaces the selected suggestion on screen
    if (!known) return KB_PASS;
    append(c);
    if (c == ' ' && line_length > 1 && line[line_length - 2] != ' ') {
        job = FIXING;
        phase = FIX_LOOK;
    }
    return KB_PASS;
}

kb_verdict_t kb_key_backspace(uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    if (job == SHOWN) {  // Backspace deletes the selected suggestion; the line is as it was
        job = IDLE;
        return KB_PASS;
    }
    if (!known || line_length == 0) {
        forget(false);  // it reached back into text the keyboard did not see typed
        return KB_PASS;
    }
    char gone = line[--line_length];
    if (gone != '<' && gone != '>') text_length--;
    if (cut && text_length < KB_CONTEXT) {
        forget(false);  // the window would reach into the start the line lost
        return KB_PASS;
    }
    drop_after(text_length);
    return KB_PASS;
}

kb_verdict_t kb_key_tab(uint32_t now) {
    if (!enabled) return KB_PASS;
    if (job == SHOWN) {  // accept: the suggestion stays, the cursor goes to its end
        emit(KB_OUT_RIGHT, 1, 0);
        for (uint8_t i = 0; best[i]; i++) append(best[i]);
        job = IDLE;
        note_key(now);
        return KB_SWALLOW;
    }
    return kb_key_other(now);
}

kb_verdict_t kb_key_enter(uint32_t now) {
    if (!enabled) return KB_PASS;
    abandon();
    drop_shown(true);
    bool again = holding && now - held_at < KB_HOLD_MS;
    holding = false;
    if (known && line_length && !again && kb_guard_holds(line, line_length)) {
        holding = true, held_at = now, last_key = now;
        return KB_SWALLOW;
    }
    forget(true);
    last_key = now;
    return KB_PASS;
}

kb_verdict_t kb_key_other(uint32_t now) {
    if (!enabled) return KB_PASS;
    note_key(now);
    drop_shown(true);
    forget(false);
    return KB_PASS;
}

// --- Suggesting (Student.rollout and choose_completion).

// Silent at the start of a sentence: the student cannot know the capital that comes next.
static bool may_suggest(void) {
    if (!known) return false;
    int i = line_length - 1;
    while (i >= 0 && line[i] == ' ') i--;
    if (i < 0) return false;
    return !(line[line_length - 1] == ' ' && (line[i] == '.' || line[i] == '?' || line[i] == '!'));
}

// The character a suggestion writes for `symbol`: a letter, a space, an apostrophe or a mark the student writes;
// 0 for a symbol that ends the suggestion (end of text, a control, <unk>, a digit).
static char char_of(uint8_t symbol) {
    if (symbol >= KB_FIRST_LETTER && symbol < KB_FIRST_LETTER + 26) return (char)('a' + symbol - KB_FIRST_LETTER);
    static const char MARKS[] = " '.,?!-";
    for (uint8_t i = 0; MARKS[i]; i++) {
        if (symbol == KB_SYMBOL_OF[MARKS[i] - 32]) return MARKS[i];
    }
    return 0;
}

static bool in_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '\'';
}

static void start_rolling(void) {
    base = ms_length();
    memcpy(ahead, next, sizeof next);
    tried = true;
    draft_length = 0, best[0] = 0;
    chance = 1, best_value = KB_MIN_GAIN;
    job = ROLLING;
}

// Show the best prefix found, if any beat silence, and forget the look-ahead.
static void finish_rolling(void) {
    ms_truncate(base);
    job = IDLE;
    if (best[0]) {
        emit(KB_OUT_TEXT, 0, best);
        emit(KB_OUT_SELECT_BACK, (uint8_t)strlen(best), 0);
        job = SHOWN;
    }
}

// One step of the greedy rollout: the likeliest next symbol settles whether the draft so far ends a word, then
// either ends the rollout or extends the draft. A prefix is worth its chance (the product of each symbol's
// probability) times its length less one, minus the chance it is wrong times the penalty.
static void roll_step(void) {
    uint8_t pick = 0;
    for (uint8_t s = 1; s < KB_SYMBOLS; s++) {
        if (ahead[s] > ahead[pick]) pick = s;
    }
    char c = char_of(pick);
    if (draft_length && (!KB_WHOLE_WORDS || !in_word(draft[draft_length - 1]) || !in_word(c))) {
        float value = chance * (draft_length - 1) - (1 - chance) * KB_PENALTY;
        if (value > best_value) best_value = value, memcpy(best, draft, draft_length), best[draft_length] = 0;
    }
    if (!c || draft_length == KB_MAX_ANSWER) {
        finish_rolling();
        return;
    }
    chance *= expf(ahead[pick]);
    draft[draft_length++] = c;
    ms_step(pick, ahead);
}

// --- Fixing (Student.fix_candidates and choose_fix).

static int compare(const char *a, uint8_t a_length, const char *b, uint8_t b_length) {
    int found = memcmp(a, b, a_length < b_length ? a_length : b_length);
    return found ? found : (int)a_length - (int)b_length;
}

// Whether `word` is one deletion, insertion, substitution or swap of neighbours away from the typed word.
static bool one_edit_away(const char *word, uint8_t length) {
    const char *low = options[0];
    uint8_t n = option_length[0], at = 0, shorter = n < length ? n : length;
    while (at < shorter && low[at] == word[at]) at++;
    if (length == n) {
        if (at == n) return false;
        if (!memcmp(low + at + 1, word + at + 1, n - at - 1)) return true;
        return at + 1 < n && low[at] == word[at + 1] && low[at + 1] == word[at] &&
               !memcmp(low + at + 2, word + at + 2, n - at - 2);
    }
    if (length == n + 1) return !memcmp(low + at, word + at + 1, n - at);
    if (length + 1 == n) return !memcmp(low + at + 1, word + at, length - at);
    return false;
}

// A listed word from the scan: kept, in order, when it shares the typed word's first letter and is one edit away.
static void consider(const char *word, uint8_t length) {
    if (word[0] != options[0][0] || !one_edit_away(word, length) || option_count == OPTIONS) return;
    uint8_t at = option_count++;
    while (at > 1 && compare(options[at - 1], option_length[at - 1], word, length) > 0) {
        memcpy(options[at], options[at - 1], option_length[at - 1]);
        option_length[at] = option_length[at - 1];
        at--;
    }
    memcpy(options[at], word, length);
    option_length[at] = length;
}

static bool touches(char a, char b) {  // two letters' keys are next to each other
    return a >= 'a' && a <= 'z' && b >= 'a' && b <= 'z' && (KB_NEIGHBOURS[a - 'a'] >> (b - 'a') & 1);
}

// edits.edit_kind: the slip that turns `meant` into the typed word.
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
    // Every candidate is one edit away, so all that is left is an extra letter in the typed word.
    char extra = low[at];
    if (at && extra == low[at - 1]) return KB_DOUBLED;
    bool near = (at && touches(low[at - 1], extra)) || (at + 1 < t && touches(low[at + 1], extra));
    return near ? KB_EXTRA_NEAR : KB_EXTRA_FAR;
}

// The typed word: listed, or not all letters, needs no fix; otherwise find the blocks its candidates are in.
static void look(void) {
    uint16_t end = line_length - 1, from = end;
    while (from > 0 && line[from - 1] != ' ') from--;
    job = IDLE;
    if (end - from > KB_MAX_WORD + 1) return;  // no listed word is one edit from it
    typed_length = (uint8_t)(end - from);
    for (uint8_t i = 0; i < typed_length; i++) {
        char c = typed[i] = line[from + i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return;
        options[0][i] = c >= 'A' && c <= 'Z' ? (char)(c - 'A' + 'a') : c;
    }
    option_length[0] = typed_length;
    if (kb_words_has(options[0], typed_length)) return;
    word_start = text_length - 1 - typed_length;
    kb_words_span(options[0][0], &scan_block, &scan_end);
    option_count = 1;
    job = FIXING;
    phase = FIX_SCAN;
}

static void scan(void) {
    for (uint8_t n = 0; n < SCAN_BLOCKS && scan_block < scan_end; n++) kb_words_read_block(scan_block++, consider);
    if (scan_block < scan_end) return;
    if (option_count == 1) {
        job = IDLE;
        return;
    }
    phase = FIX_READ;
}

static uint8_t word_symbol(char c) {
    return KB_SYMBOL_OF[c - 32];
}

// Bring the engine to the text before the typed word, and credit each option with its first letter.
static void read_before(void) {
    uint8_t longest = 0;
    for (uint8_t i = 0; i < option_count; i++) longest = option_length[i] > longest ? option_length[i] : longest;
    bool bos;
    uint16_t start;
    window_of(word_start, FIX_ROOM(longest), &bos, &start);
    if (!reach(bos, start, word_start)) return;
    if (!have_next) {
        job = IDLE;
        return;
    }
    base = ms_length();
    for (uint8_t i = 0; i < option_count; i++) {
        uint8_t at = i;
        for (; at > 0; at--) {
            uint8_t before = order[at - 1];
            if (compare(options[before], option_length[before], options[i], option_length[i]) < 0) break;
            order[at] = before;
        }
        order[at] = i;
        option_logp[i] = next[word_symbol(options[i][0])];
    }
    walk = depth = 0;
    phase = FIX_SCORE;
}

static uint8_t shared(uint8_t a, uint8_t b) {
    uint8_t n = 0;
    while (n < option_length[a] && n < option_length[b] && options[a][n] == options[b][n]) n++;
    return n;
}

static void recase(char *word, uint8_t length) {
    bool all_capitals = typed_length > 1;
    for (uint8_t i = 0; i < typed_length; i++) all_capitals &= typed[i] >= 'A' && typed[i] <= 'Z';
    for (uint8_t i = 0; i < length; i++) {
        if ((all_capitals || (i == 0 && typed[0] >= 'A' && typed[0] <= 'Z')) && word[i] >= 'a' && word[i] <= 'z') {
            word[i] = (char)(word[i] - 'a' + 'A');
        }
    }
}

// Replace the typed word and its space, on screen and in the line, with option `chosen` in the typed capitals.
static void fix_to(uint8_t chosen) {
    char fixed[KB_MAX_TEXT + 1];
    uint8_t length = option_length[chosen];
    memcpy(fixed, options[chosen], length);
    recase(fixed, length);
    fixed[length] = ' ', fixed[length + 1] = 0;
    emit(KB_OUT_BACKSPACE, typed_length + 1, 0);
    emit(KB_OUT_TEXT, 0, fixed);
    line_length -= typed_length + 1;
    text_length = word_start;
    drop_after(word_start);
    for (uint8_t i = 0; fixed[i]; i++) append(fixed[i]);
    tried = false;
}

// choose_fix: keeping weighs in KB_KEEP_WEIGHT, a candidate the weight of its kind of slip; the best one is the fix
// when it holds at least KB_FIX_AT of the posterior.
static void decide(void) {
    float scores[OPTIONS], top = option_logp[0] + KB_KEEP_WEIGHT, total = 0;
    uint8_t chosen = 0;
    scores[0] = top;
    for (uint8_t i = 1; i < option_count; i++) {
        scores[i] = option_logp[i] + KB_SLIP_WEIGHT[edit_kind(options[i], option_length[i])];
        if (scores[i] > top) top = scores[i], chosen = i;
    }
    for (uint8_t i = 0; i < option_count; i++) total += expf(scores[i] - top);
    ms_truncate(base);
    job = IDLE;
    if (chosen && 1 / total >= KB_FIX_AT) fix_to(chosen);
}

// One step of reading the options in order, each prefix once: read the next letter of the option in hand, then
// credit every option that starts with what is read with the probability of its next letter (or of the space
// after it).
static void score_step(void) {
    uint8_t w = order[walk];
    if (depth == option_length[w]) {
        if (++walk == option_count) {
            decide();
            return;
        }
        uint8_t v = order[walk];
        depth = shared(w, v);
        ms_truncate(base + depth);
        w = v;
    }
    ms_step(word_symbol(options[w][depth++]), ahead);
    for (uint8_t i = 0; i < option_count; i++) {
        if (option_length[i] < depth || memcmp(options[i], options[w], depth)) continue;
        option_logp[i] += ahead[option_length[i] > depth ? word_symbol(options[i][depth]) : KB_SYMBOL_OF[0]];
    }
}

static void fix_work(void) {
    switch (phase) {
        case FIX_LOOK:
            look();
            return;
        case FIX_SCAN:
            scan();
            return;
        case FIX_READ:
            read_before();
            return;
        case FIX_SCORE:
            score_step();
            return;
    }
}

void kb_work(uint32_t now) {
    if (!enabled || !known) return;
    if (job == FIXING) {
        fix_work();
        return;
    }
    if (job == ROLLING) {
        roll_step();
        return;
    }
    bool bos;
    uint16_t start;
    window_of(text_length, ROLL_ROOM, &bos, &start);
    if (!reach(bos, start, text_length)) return;
    if (job == IDLE && !tried && !holding && have_next && now - last_key >= KB_PAUSE_MS && may_suggest()) {
        start_rolling();
    }
}
