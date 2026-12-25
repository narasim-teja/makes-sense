#include "keyboard.h"

#include "fix.h"
#include "light.h"
#include "line.h"
#include "message.h"
#include "model.h"
#include "screen.h"
#include "suggest.h"
#include "view.h"
#include "words.h"

// What each key does, and what the keyboard works on between keys. The jobs themselves are next door: fix.h,
// suggest.h, light.h, and message.h for the guard. They read the line (line.h), and step the model through the view
// of it the engine holds (view.h). A fix and a suggestion are never worked on at the same time.

static kb_mode_t mode = KB_GHOST_TEXT;
static uint32_t last_key;
static uint8_t accepted;  // characters a Tab-only accept typed, while a Backspace next would take them back
static bool holding;      // a message is held at Enter, since `held_at`
static uint32_t held_at;

// --- The line starts over.

// Nothing worked out for the line before holds for the one just started.
static void line_started(void) {
    kb_fix_clear();
    kb_suggest_stop();
    kb_suggest_forget();
    kb_suggest_again();
    kb_light_clear();
    accepted = 0;
    kb_trace(kb_line->known ? "line-new" : "line-unknown", "", kb_message_length(), 0);
}

static void start_message(void) {
    kb_line_start(true);
    kb_message_start();
    line_started();
}

// The cursor went somewhere the keyboard cannot see. The message goes on: what was typed is still on screen.
static void lose_line(void) {
    kb_line_start(false);
    line_started();
}

// The character before the cursor is deleted.
static void take_back(void) {
    kb_message_back();
    if (!kb_line_back()) line_started();
}

bool kb_open(const uint8_t *packed_model, const uint8_t *packed_words, const uint8_t *packed_guard) {
    if (!ms_open(packed_model) || !kb_words_open(packed_words) || !kb_message_open(packed_guard)) return false;
    kb_screen_clear();
    holding = false;
    mode = KB_GHOST_TEXT;
    start_message();
    return true;
}

bool kb_enabled(void) {
    return mode != KB_OFF;
}

bool kb_showing(void) {
    return kb_suggest_shown();
}

bool kb_offering(void) {
    return kb_suggest_offered();
}

bool kb_holding(void) {
    return holding;
}

kb_mode_t kb_mode(void) {
    return mode;
}

// --- Keys.

// A fix decided ahead is carried out once its space is on screen: at the next kb_work, or before the next key.
static void land_fix(void) {
    if (kb_fix_land()) kb_suggest_again();
}

// Before any key: a step in progress is dropped. A fix can go on from the step before (a key that stops it says so);
// a suggestion cannot, and every key stops it anyway.
static void settle(void) {
    land_fix();
    if (!kb_view_busy()) return;
    if (kb_view_cancel() == KB_STEP_READ) return;
    if (kb_fix_busy()) {
        kb_fix_step_cancelled();
    } else {
        kb_suggest_stop();
    }
}

static void stop(void) {
    kb_fix_stop();
    kb_suggest_stop();
}

static void note_key(uint32_t now) {
    last_key = now;
    accepted = 0;
    holding = false;
    kb_suggest_again();
}

void kb_new_line(void) {
    settle();
    if (mode != KB_OFF) start_message();
}

// A fix or a suggestion being worked out goes on (a suggestion appears as the new mode shows it); one already shown
// or waiting is taken back, and the line may be suggested for again. Off forgets everything: keys pass unseen.
void kb_set_mode(kb_mode_t to) {
    settle();
    if (to != mode) {
        kb_suggest_withdraw();
        kb_suggest_again();
        accepted = 0;
    }
    if (to == KB_OFF && mode != KB_OFF) {
        lose_line();
        kb_message_start();
        holding = false;
    }
    mode = to;
    kb_trace("mode", to == KB_OFF ? "off" : to == KB_TAB_ONLY ? "tab" : "ghost", 0, 0);
}

kb_verdict_t kb_key_char(char c, uint32_t now) {
    settle();
    if (mode == KB_OFF) return KB_PASS;
    note_key(now);
    kb_suggest_stop();
    kb_suggest_forget();  // the typed key replaces the selected suggestion on screen
    if (c != ' ' || !kb_fix_fits()) kb_fix_stop();
    kb_message_append(c);
    bool was_known = kb_line->known;
    if (kb_line_type(c)) {
        uint16_t length = kb_line->typed_length;
        if (c == ' ' && length > 1 && kb_line->typed[length - 2] != ' ') kb_fix_start(now);
    } else if (kb_line->known && !was_known) {
        kb_trace("line-known", "", kb_message_length(), 0);
    }
    return KB_PASS;
}

kb_verdict_t kb_key_backspace(uint32_t now) {
    settle();
    if (mode == KB_OFF) return KB_PASS;
    uint8_t undo = now - last_key < KB_UNDO_MS ? accepted : 0;
    note_key(now);
    stop();
    bool shown = kb_suggest_shown();
    kb_suggest_forget();  // one waiting for Tab is not on screen: Backspace deletes what was typed
    if (shown) return KB_PASS;  // Backspace deletes the selected suggestion; the line is as it was
    if (!undo) {
        take_back();
        return KB_PASS;
    }
    // The whole Tab-only accept goes, and the line is not suggested for again.
    kb_screen_type(KB_OUT_BACKSPACE, undo, 0);
    while (undo--) take_back();
    kb_suggest_hush();
    return KB_SWALLOW;
}

kb_verdict_t kb_key_tab(uint32_t now) {
    settle();
    if (mode == KB_OFF || !kb_suggest_offered()) return kb_key_other(now);
    uint8_t typed = kb_suggest_accept();  // the cursor goes to the suggestion's end
    note_key(now);
    accepted = typed;
    return KB_SWALLOW;
}

// The guard at an Enter that may send: true when it holds the message (once).
static bool holds_at_enter(uint32_t now) {
    stop();
    kb_suggest_withdraw();
    bool again = holding && now - held_at < KB_HOLD_MS;
    holding = false;
    float score;
    kb_found_t found = kb_message_check(&score);
    if (again || found == KB_FOUND_NOTHING) {
        kb_trace(again ? "send-anyway" : "send", "", (int32_t)(100 * score), kb_line->known);
        return false;
    }
    holding = true, held_at = now, last_key = now;
    accepted = 0;  // Backspace is no longer the key right after an accept
    kb_trace("hold", found == KB_FOUND_SECRET ? "secret" : "abuse", (int32_t)(100 * score), kb_line->known);
    return true;
}

kb_verdict_t kb_key_enter(uint32_t now) {
    settle();
    if (mode == KB_OFF) return KB_PASS;
    if (holds_at_enter(now)) return KB_SWALLOW;
    start_message();
    last_key = now;
    return KB_PASS;
}

kb_verdict_t kb_key_enter_modified(uint32_t now) {
    settle();
    if (mode == KB_OFF) return KB_PASS;
    if (holds_at_enter(now)) return KB_SWALLOW;
    return kb_key_other(now);
}

kb_verdict_t kb_key_other(uint32_t now) {
    settle();
    if (mode == KB_OFF) return KB_PASS;
    note_key(now);
    stop();
    kb_suggest_withdraw();
    lose_line();
    kb_message_moved();
    return KB_PASS;
}

// --- Between keys.

void kb_work(uint32_t now) {
    land_fix();
    if (mode == KB_OFF || !kb_line->known) return;
    if (kb_view_busy()) {
        kb_step_t done = kb_view_work();
        if (done == KB_STEP_READ && kb_line->text_length && kb_view_end() == kb_line->text_length) {
            kb_light_set(kb_view_next());
        }
        if (done == KB_STEP_LOOK && kb_fix_busy()) kb_fix_stepped();
        return;
    }
    if (kb_fix_busy()) {
        if (kb_fix_work(now)) kb_suggest_again();
        return;
    }
    if (kb_suggest_busy()) {
        kb_suggest_work(now, mode == KB_TAB_ONLY);
        return;
    }
    bool offered = kb_suggest_offered();
    if (!offered && kb_fix_start_early(now)) return;
    if (!kb_line_read(kb_line->text_length, KB_SUGGEST_ROOM)) return;
    bool paused = now - last_key >= KB_PAUSE_MS;
    // Without scores after the line (the model reads nothing of a lone '<'), there is nothing to go on from.
    if (paused && !offered && !holding && kb_view_next() && kb_suggest_may()) kb_suggest_start(last_key, now);
}
