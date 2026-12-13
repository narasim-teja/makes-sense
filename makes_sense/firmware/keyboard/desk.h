// A text field with the keyboard between it and the person typing: the computer's side, for the tests on a computer
// and the web page. The firmware has none (the computer is the field). Typing replaces a selection, Backspace
// deletes it (or one character), Right collapses it, and what the keyboard types itself (kb_output) lands the same
// way. The selection is always the last desk_selection() characters.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "keyboard.h"

#define DESK_TEXT 8192  // characters kept; a longer text keeps its last half

typedef enum { DESK_BACKSPACE, DESK_TAB, DESK_ENTER, DESK_ENTER_MODIFIED, DESK_OTHER } desk_key_t;

// Empty the field.
void desk_clear(void);

// A key the person presses: the keyboard hears it, what it types lands, and a key it passes does what it does.
kb_verdict_t desk_char(char c, uint32_t now);
kb_verdict_t desk_key(desk_key_t key, uint32_t now);

// `calls` calls of kb_work, each followed by what it typed landing.
void desk_work(uint32_t now, uint16_t calls);

// The field's text (desk_length() characters, terminated), and how many of its last characters are selected.
const char *desk_text(void);
uint16_t desk_length(void);
uint8_t desk_selection(void);

// For each character of the text: 1 if the keyboard typed it, 0 if the person did.
const uint8_t *desk_typed_by_keyboard(void);
