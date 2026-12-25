#include "line.h"

#include <string.h>

#include "chars.h"
#include "rules.h"
#include "symbols.h"
#include "view.h"

static kb_line_t line;
const kb_line_t *const kb_line = &line;

// The letters typed on an unknown line since the cursor move, while they are all letters: at the space they become
// the known line's first word, as context only (it may end a word the keyboard never saw, so it is never fixed).
static char unseen[KB_MAX_WORD];
static uint8_t unseen_length;
static bool unseen_lost;

// --- The window.

// Whether the model reads <s> before text[start]: only at the start of a line whose start the keyboard has.
static bool opens(uint16_t start) {
    return !start && !line.cut && !line.moved;
}

// rows._tail: where the last `room` characters of text[0, end) start, moved on to the first word that starts among
// them, if one does.
static uint16_t tail(uint16_t end, uint8_t room) {
    if (end <= room) return 0;
    for (uint16_t i = end - room; i + 1 < end; i++) {
        if (line.text[i] == ' ') return i + 1;
    }
    return end - room;
}

// rows.typed_window without its fallback: where the window starts while the word that starts at text[word] is typed.
// It depends only on the text before that word, so one answer is kept until the word or the text before it changes.
static uint16_t window_start(uint16_t word) {
    static uint16_t start, for_word;
    static uint32_t for_edits;
    if (for_word == word && for_edits == line.edits) return start;
    start = 0, for_word = word, for_edits = line.edits;
    uint16_t n = opens(0);
    for (uint16_t i = 0; i < word; i++) {
        if (line.text[i] != ' ') {
            n++;
            continue;
        }
        n += i == start || line.text[i - 1] != ' ';
        if (n > KB_WINDOW_FULL) {
            start = tail(i + 1, KB_WINDOW_KEPT);
            n = kb_view_symbols(line.text, start, i + 1);
        }
    }
    return start;
}

static uint16_t word_at(uint16_t end) {
    while (end > 0 && line.text[end - 1] != ' ') end--;
    return end;
}

bool kb_line_read(uint16_t end, uint8_t room) {
    uint16_t start = window_start(word_at(end));
    bool bos = opens(start);
    if (bos + kb_view_symbols(line.text, start, end) > room) {
        bos = opens(0) && end + 1 <= room;
        start = bos ? 0 : tail(end, room);
    }
    return kb_view_reach(line.text, bos, start, end);
}

// --- The line.

static bool read_by_model(char c) {
    return c != '<' && c != '>';
}

static void clear(bool known, bool moved) {
    line.edits++;
    line.typed_length = line.text_length = 0;
    line.known = known, line.moved = moved, line.cut = false;
    unseen_length = 0, unseen_lost = false;
    kb_view_clear();
}

void kb_line_start(bool known) {
    clear(known, false);
}

// Drop about the first half of a full line, up to where a window starts, so that later windows start where they would
// have on the whole line; the engine forgets its view.
static void shorten(void) {
    uint16_t drop = 0, drop_text = window_start(word_at(line.text_length / 2));
    if (drop_text) {
        for (uint16_t n = 0; n < drop_text; drop++) n += read_by_model(line.typed[drop]);
    } else {  // hardly a space in it: no window has moved
        for (; drop < KB_LINE / 2; drop++) drop_text += read_by_model(line.typed[drop]);
    }
    line.edits++;
    line.typed_length -= drop, line.text_length -= drop_text;
    memmove(line.typed, line.typed + drop, line.typed_length);
    memmove(line.text, line.text + drop_text, line.text_length);
    line.cut = true;
    kb_view_clear();
}

void kb_line_append(char c) {
    if (line.typed_length == KB_LINE) shorten();
    line.typed[line.typed_length++] = c;
    if (read_by_model(c)) line.text[line.text_length++] = c;
}

// A space after a cursor move: the known line starts after it, or with the word before it when all of it was seen.
static void start_after_move(void) {
    uint8_t count = unseen_lost ? 0 : unseen_length;
    clear(true, true);
    if (!count) return;
    for (uint8_t i = 0; i < count; i++) kb_line_append(unseen[i]);
    kb_line_append(' ');
}

bool kb_line_type(char c) {
    if (!line.known) {
        if (c == ' ') {
            start_after_move();
        } else if (kb_in_word(c) && unseen_length < sizeof unseen) {
            unseen[unseen_length++] = c;
        } else {
            unseen_lost = true;
        }
        return false;
    }
    if (line.moved && line.typed_length == 0 && c == ' ') return false;  // a moved line starts at a word, as windows do
    kb_line_append(c);
    return true;
}

void kb_line_drop(uint16_t count) {
    line.edits++;
    while (count--) line.text_length -= read_by_model(line.typed[--line.typed_length]);
    kb_view_cut(line.text_length);
}

bool kb_line_back(void) {
    if (line.known && line.typed_length) {
        kb_line_drop(1);
        if (!line.cut || line.text_length >= KB_CONTEXT) return true;
    }
    kb_line_start(false);
    unseen_lost = true;  // the word being typed is one the keyboard did not see all of
    return false;
}
