/* What our own files of the far image share. The shared C has its own headers: display.h, which display.c answers, and program.h. */
#pragma once

#include "cpu.h"

typedef __SIZE_TYPE__ size_t;

u32 clock_read(u32 *ms, u32 *tick); /* the firmware's ms count and the timer's, and the two as cycles */

/* The mailbox's fields, as the computer writes them for a request. */
static inline u32 mailbox_cycles(void) {
    return REG16(MAILBOX_CYCLES_LOW) | (u32)REG16(MAILBOX_CYCLES_HIGH) << 16;
}

/* Whether a request is being served, in a register SERDB reads even when the CPU is stuck. */
static inline void crumb(u32 stage) { REG8(BREADCRUMB) = (u8)stage; }

/* What a request answers: EXEC reports cycles and sum to the computer. */
struct far_answer {
    u32 cycles;
    u32 sum;
};
extern struct far_answer far_answer;

void far_main(u32 request);
u32 selftest(u32 seed);
void *memset(void *d, int c, size_t n);
void *memcpy(void *d, const void *s, size_t n);
