#include "suggest.h"

#include <string.h>

#include "chars.h"
#include "line.h"
#include "screen.h"
#include "view.h"
#include "words.h"

// LISTING reads the word list before ROLLING; then one is SHOWN on screen, or is WAITING for Tab (Tab-only).
typedef enum { NONE, LISTING, ROLLING, SHOWN, WAITING } state_t;
static state_t state;
static bool tried;  // a suggestion was already worked out for the line as it is
static uint32_t started;

// The greedy continuation so far, its chance, and the best prefix found.
static char draft[KB_MAX_ANSWER + 1], best[KB_MAX_ANSWER + 1];
static uint8_t draft_length;
static float chance, best_value;

// While `in_listed`, the rollout is still in the word the cursor was in, `word` so far, and writes it only toward one
// of the listed words that start like it; `listed_over` says more than KB_MAX_LISTED do.
static char word[KB_MAX_WORD], listed[KB_MAX_LISTED][KB_MAX_WORD];
static uint8_t word_length, listed_length[KB_MAX_LISTED], listed_count;
static bool in_listed, listed_over;

// Silent at the start of a sentence: the student cannot know the capital that comes next.
bool kb_suggest_may(void) {
    if (tried) return false;
    const char *typed = kb_line->typed;
    int i = kb_line->typed_length - 1;
    while (i >= 0 && typed[i] == ' ') i--;
    if (i < 0) return false;
    return !(typed[kb_line->typed_length - 1] == ' ' && (typed[i] == '.' || typed[i] == '?' || typed[i] == '!'));
}

void kb_suggest_again(void) {
    tried = false;
}

void kb_suggest_hush(void) {
    tried = true;
}

bool kb_suggest_busy(void) {
    return state == LISTING || state == ROLLING;
}

bool kb_suggest_offered(void) {
    return state == SHOWN || state == WAITING;
}

bool kb_suggest_shown(void) {
    return state == SHOWN;
}

void kb_suggest_stop(void) {
    if (!kb_suggest_busy()) return;  // one on offer is left for kb_suggest_withdraw or kb_suggest_forget
    kb_view_look_back(0);
    state = NONE;
}

void kb_suggest_forget(void) {
    if (kb_suggest_offered()) state = NONE;
}

void kb_suggest_withdraw(void) {
    if (state == SHOWN) kb_screen_type(KB_OUT_BACKSPACE, 1, 0);
    kb_suggest_forget();
}

uint8_t kb_suggest_accept(void) {
    bool shown = state == SHOWN;
    if (shown) {
        kb_screen_type(KB_OUT_RIGHT, 1, 0);
    } else {
        kb_screen_type(KB_OUT_TEXT, 0, best);
    }
    kb_screen_keep(best);
    state = NONE;
    return shown ? 0 : (uint8_t)strlen(best);
}

// Offer the best prefix found, if any beat silence, and give the look-ahead back.
static void finish(uint32_t now, bool waits) {
    kb_suggest_stop();
    kb_trace(best[0] ? "suggest" : "silent", best, (int32_t)(100 * best_value), (int32_t)(now - started));
    if (!best[0]) return;
    if (waits) {
        state = WAITING;
        return;
    }
    kb_screen_type(KB_OUT_TEXT, 0, best);
    kb_screen_type(KB_OUT_SELECT_BACK, (uint8_t)strlen(best), 0);
    state = SHOWN;
}

// predict.word_in_progress and listed_completions: the word the cursor is in, and the listed words that start
// like it, read a few blocks of the list per call. With none the keyboard stays silent; with more than
// KB_MAX_LISTED the rollout runs free.
void kb_suggest_start(uint32_t last_key, uint32_t now) {
    started = last_key;
    tried = true;
    draft_length = 0, best[0] = 0;
    chance = 1, best_value = KB_MIN_GAIN;
    in_listed = false;
    const char *text = kb_line->text;
    uint16_t end = kb_line->text_length, from = end;
    while (from > 0 && kb_in_word(text[from - 1])) from--;
    while (from < end && text[from] == '\'') from++;  // an opening quote is not part of the word
    if (!KB_LISTED_WORDS || from == end) {
        state = ROLLING;
        return;
    }
    if (end - from > KB_MAX_WORD) {  // no listed word is this long
        finish(now, false);
        return;
    }
    word_length = (uint8_t)(end - from);
    for (uint8_t i = 0; i < word_length; i++) word[i] = kb_lower(text[from + i]);
    listed_count = 0, listed_over = false;
    kb_words_scan_start(word[0]);
    state = LISTING;
}

static void consider(const char *candidate, uint8_t length) {
    if (length < word_length || memcmp(candidate, word, word_length)) return;
    if (listed_count == KB_MAX_LISTED) {
        listed_over = true;
        return;
    }
    memcpy(listed[listed_count], candidate, length);
    listed_length[listed_count++] = length;
}

static void list(uint32_t now, bool waits) {
    if (!kb_words_scan(consider)) return;
    if (!listed_count) {
        finish(now, waits);
        return;
    }
    in_listed = !listed_over;
    state = ROLLING;
}

// Whether `symbol` keeps a listed word reachable after `word`: a letter one of them continues with, or anything
// that ends a word once `word` is one of them.
static bool keeps_listed(uint8_t symbol) {
    char c = kb_char_of(symbol);
    bool letter = c && kb_in_word(c);
    for (uint8_t i = 0; i < listed_count; i++) {
        uint8_t length = listed_length[i];
        if (length < word_length || memcmp(listed[i], word, word_length)) continue;
        if (letter ? length > word_length && listed[i][word_length] == c : length == word_length) return true;
    }
    return false;
}

// One step of the greedy rollout: the likeliest next symbol settles whether the draft so far ends a word, then
// either ends the rollout or extends the draft. A prefix is worth its chance (the product of each symbol's
// probability, renormalised over the symbols the list allows while `in_listed`) times its length less one, minus the
// chance it is wrong times the penalty.
static void roll(uint32_t now, bool waits) {
    const float *scores = draft_length ? kb_view_ahead() : kb_view_next();
    uint8_t pick = KB_SYMBOLS;
    float allowed = 0;
    for (uint8_t s = 0; s < KB_SYMBOLS; s++) {
        if (in_listed && !keeps_listed(s)) continue;
        if (in_listed) allowed += kb_likelihood(scores[s]);
        if (pick == KB_SYMBOLS || scores[s] > scores[pick]) pick = s;
    }
    char c = kb_char_of(pick);
    if (draft_length && (!KB_WHOLE_WORDS || !kb_in_word(draft[draft_length - 1]) || !kb_in_word(c))) {
        float value = chance * (draft_length - 1) - (1 - chance) * KB_PENALTY;
        if (value > best_value) best_value = value, memcpy(best, draft, draft_length), best[draft_length] = 0;
    }
    if (!c || draft_length == KB_MAX_ANSWER) {
        finish(now, waits);
        return;
    }
    chance *= in_listed ? kb_likelihood(scores[pick]) / allowed : kb_likelihood(scores[pick]);
    draft[draft_length++] = c;
    if (in_listed && kb_in_word(c)) {
        word[word_length++] = c;
    } else {
        in_listed = false;  // the word in progress has ended; the rest runs free
    }
    kb_view_look(pick);
}

void kb_suggest_work(uint32_t now, bool waits) {
    if (state == LISTING) {
        list(now, waits);
    } else if (state == ROLLING) {
        roll(now, waits);
    }
}
