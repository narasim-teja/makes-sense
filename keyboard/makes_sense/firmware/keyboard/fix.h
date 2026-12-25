// Fixing a word (Student.fix_candidates and choose_fix): the listed words one slip away from a typed word the list
// does not hold are weighed against it, and one replaces it when it is likely enough.
//
// Between keys the keyboard is mostly idle, so it weighs the word being typed as if its space came next. When the
// space does come, the fix is already decided (or partly weighed, and goes on).
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Look at the word the line ends with, ahead of its space. False when there is none, or it was already looked at.
bool kb_fix_start_early(uint32_t now);

// Whether what was weighed ahead is for the word the line ends with, as it is on screen now: a space keeps it going.
bool kb_fix_fits(void);

// The space after a word just joined the line: fix the word, going on from what was weighed ahead when that fits.
void kb_fix_start(uint32_t now);

// A word being weighed: whether there is one; one small piece of work on it (at most one model step), true when that
// changed the line; its look-ahead step finished, or was cancelled; and giving it up.
bool kb_fix_busy(void);
bool kb_fix_work(uint32_t now);
void kb_fix_stepped(void);
void kb_fix_step_cancelled(void);
void kb_fix_stop(void);

// Carry out a fix decided ahead of its space, now that the space is on screen. True when that changed the line.
bool kb_fix_land(void);

// Give up the word and forget any decision: the line is gone.
void kb_fix_clear(void);
