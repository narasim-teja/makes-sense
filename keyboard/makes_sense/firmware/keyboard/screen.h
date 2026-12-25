// What the keyboard itself puts on screen: the queue kb_output() hands to the caller, and the text that becomes part
// of what was typed.
#pragma once
#include "keyboard.h"

// Queue something to type. `text` is for KB_OUT_TEXT, and null for the others.
void kb_screen_type(kb_out_kind_t kind, uint8_t count, const char *text);

// Text the keyboard put at the cursor stays: it joins the model's line and the guard's message.
void kb_screen_keep(const char *text);

// Forget what is queued.
void kb_screen_clear(void);
