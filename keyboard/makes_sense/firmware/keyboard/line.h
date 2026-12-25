// The line typed since Enter, as far as the keyboard can follow it, and the window of it the model reads. After a
// cursor key or a shortcut the line is not `known`: the cursor may sit inside a word the keyboard never saw, so it
// neither suggests nor fixes. The next space starts a known line that is `moved`: it starts at a word but not at the
// start of the text, so the model reads it without <s>. The word typed just before that space starts the line, as
// context only.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define KB_LINE 512  // characters remembered; a longer line keeps its last half

typedef struct {
    char typed[KB_LINE];  // as typed
    char text[KB_LINE];   // as the model reads it: without '<' and '>', which rows.window drops
    uint16_t typed_length, text_length;
    bool known, moved;
    bool cut;        // the line has outgrown KB_LINE and lost its start
    uint32_t edits;  // changes other than typing at its end
} kb_line_t;

// The line, to read. It changes only through the functions below, which keep the engine's view (view.h) true to it.
extern const kb_line_t *const kb_line;

// Start an empty line: known (after Enter), or not (the cursor went somewhere the keyboard cannot see).
void kb_line_start(bool known);

// A character was typed. True when it joined a known line; false when it only ends up on screen.
bool kb_line_type(char c);

// The character before the cursor was deleted. False when the line is not known afterwards: the cursor reached back
// into text the keyboard did not see typed, or the window would reach into the start the line lost.
bool kb_line_back(void);

// The keyboard itself put `c` at the end of a known line, or took its last `count` characters back.
void kb_line_append(char c);
void kb_line_drop(uint16_t count);

// One step toward the model having read the window of text[0, end) in at most `room` symbols, cut as predict.py cuts
// it (rows.typed_window). True when it has, and no step was begun.
bool kb_line_read(uint16_t end, uint8_t room);
