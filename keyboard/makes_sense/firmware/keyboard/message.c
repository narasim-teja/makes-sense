#include "message.h"

#include <string.h>

#ifndef KB_NO_GUARD
#    include "guard.h"
#    include "secrets.h"
#endif

#define MESSAGE 512  // characters remembered; a longer message keeps its last half

static char message[MESSAGE];
static uint16_t length;
static uint16_t run;      // where the typing since the last cursor move starts
static bool secret_seen;  // a secret was found in the half a full message let go

#ifdef KB_NO_GUARD
bool kb_message_open(const uint8_t *packed_guard) {
    (void)packed_guard;
    return true;
}

static bool has_secret(void) {
    return false;
}

kb_found_t kb_message_check(float *score) {
    *score = 0;
    return KB_FOUND_NOTHING;
}
#else
bool kb_message_open(const uint8_t *packed_guard) {
    return kb_guard_open(packed_guard);
}

static bool has_secret(void) {
    return kb_has_secret(message, length);
}

kb_found_t kb_message_check(float *score) {
    *score = length ? kb_guard_score(message, length) : 0;
    if (secret_seen || has_secret()) return KB_FOUND_SECRET;
    return kb_guard_abusive(*score) ? KB_FOUND_ABUSE : KB_FOUND_NOTHING;
}
#endif

void kb_message_start(void) {
    length = run = 0;
    secret_seen = false;
}

void kb_message_append(char c) {
    if (length == MESSAGE) {
        secret_seen |= has_secret();
        memmove(message, message + MESSAGE / 2, MESSAGE / 2);
        length = MESSAGE / 2;
        run = run > MESSAGE / 2 ? run - MESSAGE / 2 : 0;
    }
    message[length++] = c;
}

void kb_message_back(void) {
    if (length > run) length--;
}

void kb_message_drop(uint8_t count) {
    length -= count;
}

void kb_message_moved(void) {
    run = length;
}

uint16_t kb_message_length(void) {
    return length;
}
