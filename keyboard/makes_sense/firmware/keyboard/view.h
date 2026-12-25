// What the model engine holds, and every step it takes: the window of the line it has read (the view), and a
// look-ahead past it, which a fix or a suggestion takes and gives back. Nothing else in keyboard/ steps the engine.
//
// A step is taken in pieces, one layer per kb_view_work, so a key is never held up for a whole step. A key that comes
// in between cancels the step (kb_view_cancel), and the view is put back to what the engine holds.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Hold nothing.
void kb_view_clear(void);

// One step toward the engine holding [<s>] text[start, end), with the scores after it. True when it already does, and
// no step was begun. `text` is the line's, and stays where it is while the view holds some of it.
bool kb_view_reach(const char *text, bool bos, uint16_t start, uint16_t end);

// Hold nothing past text[end].
void kb_view_cut(uint16_t end);

// Where the view ends in the text.
uint16_t kb_view_end(void);

// The log-probability of each symbol after the view, or null while they are not known.
const float *kb_view_next(void);

// The symbols the model reads for text[from, to): a space right after a space is folded into it.
uint16_t kb_view_symbols(const char *text, uint16_t from, uint16_t to);

// A look-ahead: begin a step that reads `symbol` past what is held; once it is done kb_view_ahead() has the scores
// after it. kb_view_look_back keeps the look-ahead's first `depth` symbols, 0 to end it.
void kb_view_look(uint8_t symbol);
const float *kb_view_ahead(void);
void kb_view_look_back(uint8_t depth);

// A step in progress: whether there is one; one more piece of it, returning what it was for when that was the last
// piece; and dropping it, returning what it was for.
typedef enum { KB_STEP_NONE, KB_STEP_READ, KB_STEP_LOOK } kb_step_t;
bool kb_view_busy(void);
kb_step_t kb_view_work(void);
kb_step_t kb_view_cancel(void);

// The probability a log-probability stands for.
float kb_likelihood(float logp);
