// Suggesting what comes next (Student.rollout and choose_completion): the model's likeliest continuation, one symbol
// at a time, and the prefix of it worth most.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "rules.h"
#include "symbols.h"

// The most symbols of the line the model reads before a suggestion: the room Student.rollout leaves.
#define KB_SUGGEST_ROOM (KB_CONTEXT - 1 - KB_MAX_ANSWER)

// Whether the line may be suggested for: not at the start of a sentence, and not twice as it is.
// kb_suggest_again allows it once more, and kb_suggest_hush does not until then.
bool kb_suggest_may(void);
void kb_suggest_again(void);
void kb_suggest_hush(void);

// Work out a suggestion for the line, once the model has read it and has scores after it (kb_view_next): start, whether
// one is being worked out, one small piece of work (at most one model step), and giving it up. One that is found is
// offered: put on screen, selected, or left waiting for Tab when it `waits`.
void kb_suggest_start(uint32_t last_key, uint32_t now);
bool kb_suggest_busy(void);
void kb_suggest_work(uint32_t now, bool waits);
void kb_suggest_stop(void);

// One on offer: whether there is one, and whether it is on screen. Tab accepts it: that returns how many characters
// were typed just then, 0 when they were on screen already. Any other key withdraws it: from the screen too, or only
// forgotten when what the user did has already replaced it.
bool kb_suggest_offered(void);
bool kb_suggest_shown(void);
uint8_t kb_suggest_accept(void);
void kb_suggest_withdraw(void);
void kb_suggest_forget(void);
