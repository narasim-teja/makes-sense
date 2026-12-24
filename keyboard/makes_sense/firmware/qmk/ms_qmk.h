// Glue between QMK and the keyboard's jobs (keyboard/keyboard.h): keys in, typed text and key lights out.
#pragma once
#include "quantum.h"

enum ms_keycodes {
    MS_TOGG = SAFE_RANGE,  // Fn + Space: ghost text, then Tab-only, then off
    MS_STAT,               // Fn + Y: type out how long the model takes on this chip
};

void ms_qmk_init(void);
// False when the key was taken: one of ours, or one the keyboard handled itself (accepting a suggestion,
// holding a message).
bool ms_qmk_key(uint16_t keycode, keyrecord_t *record);
void ms_qmk_work(void);
// Light the three likeliest next letters, Tab while it would type or accept a suggestion, Enter while a message is
// held, and the letters and Space for a moment after Fn + Space: green for ghost text, blue for Tab-only, red off.
void ms_qmk_light(uint8_t led_min, uint8_t led_max);
