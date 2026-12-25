// The chance of each letter coming next, for lighting the keys. keyboard.h declares what reads it (kb_light,
// kb_light_top, kb_light_level).
#pragma once

// Take the chances from the scores after the line, or have none.
void kb_light_set(const float *next);
void kb_light_clear(void);
