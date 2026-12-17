#include "desk.h"

#include <string.h>

static char text[DESK_TEXT + 1];
static uint8_t by_keyboard[DESK_TEXT];
static uint16_t length;
static uint8_t selection;

void desk_clear(void) {
    length = selection = 0;
    text[0] = 0;
}

static void make_room(uint16_t more) {
    while (length + more > DESK_TEXT) {
        uint16_t drop = length / 2;
        memmove(text, text + drop, length - drop);
        memmove(by_keyboard, by_keyboard + drop, length - drop);
        length -= drop;
    }
}

static void insert(const char *s, uint16_t count, uint8_t keyboard) {
    length -= selection;
    selection = 0;
    make_room(count);
    memcpy(text + length, s, count);
    memset(by_keyboard + length, keyboard, count);
    length += count;
    text[length] = 0;
}

static void delete_back(void) {
    uint16_t gone = selection ? selection : 1;
    length = gone < length ? length - gone : 0;
    selection = 0;
    text[length] = 0;
}

static void apply(void) {
    kb_out_t out;
    while (kb_output(&out)) {
        switch (out.kind) {
            case KB_OUT_TEXT:
                insert(out.text, (uint16_t)strlen(out.text), 1);
                break;
            case KB_OUT_SELECT_BACK:
                selection = out.count;
                break;
            case KB_OUT_RIGHT:
                selection = 0;
                break;
            case KB_OUT_BACKSPACE:
                for (uint8_t i = 0; i < out.count; i++) delete_back();
                break;
        }
    }
}

// As on the keyboard (ms_qmk.c), what the keyboard types while handling a key reaches the screen before the key.
kb_verdict_t desk_char(char c, uint32_t now) {
    kb_verdict_t verdict = kb_key_char(c, now);
    apply();
    if (verdict == KB_PASS) insert(&c, 1, 0);
    return verdict;
}

kb_verdict_t desk_key(desk_key_t key, uint32_t now) {
    kb_verdict_t verdict;
    switch (key) {
        case DESK_BACKSPACE:
            verdict = kb_key_backspace(now);
            break;
        case DESK_TAB:
            verdict = kb_key_tab(now);
            break;
        case DESK_ENTER:
            verdict = kb_key_enter(now);
            break;
        case DESK_ENTER_MODIFIED:
            verdict = kb_key_enter_modified(now);
            break;
        default:
            verdict = kb_key_other(now);
            break;
    }
    apply();
    if (verdict != KB_PASS) return verdict;
    if (key == DESK_BACKSPACE) {
        delete_back();
    } else if (key == DESK_ENTER) {  // a new line after any selection, which it collapses
        selection = 0;
        insert("\n", 1, 0);
    } else if (key == DESK_TAB) {
        insert("\t", 1, 0);
    }
    return verdict;
}

void desk_work(uint32_t now, uint16_t calls) {
    for (uint16_t i = 0; i < calls; i++) {
        kb_work(now);
        apply();
    }
}

const char *desk_text(void) {
    return text;
}

uint16_t desk_length(void) {
    return length;
}

uint8_t desk_selection(void) {
    return selection;
}

const uint8_t *desk_typed_by_keyboard(void) {
    return by_keyboard;
}
