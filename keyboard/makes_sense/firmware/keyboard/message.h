// What the guard reads: the message typed since Enter, kept through cursor moves since it is still on screen. Keys
// typed after a move go on its end wherever the cursor went, so the guard reads all that was typed, never less.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Point the guard at its packed classifier. False if this build cannot read it. A build with KB_NO_GUARD has no
// guard: it reads nothing and lets every message go.
bool kb_message_open(const uint8_t *packed_guard);

// A new message: Enter sent the one before.
void kb_message_start(void);

// A character was added at the end; the last one was deleted; the keyboard took back its last `count` itself.
void kb_message_append(char c);
void kb_message_back(void);
void kb_message_drop(uint8_t count);

// The cursor moved: a Backspace takes back only what is typed from here on.
void kb_message_moved(void);

uint16_t kb_message_length(void);

// What the guard finds in the message, and the abuse classifier's score.
typedef enum { KB_FOUND_NOTHING, KB_FOUND_SECRET, KB_FOUND_ABUSE } kb_found_t;
kb_found_t kb_message_check(float *score);
