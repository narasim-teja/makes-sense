/* The AEON R2 from C: memory at the width it was written, the special registers, the tick timer, interrupts. The numbers are
   aeon.spr's, in the program's chip.h.

   The AEON loads data little-endian and the compiler assumes big-endian (aeon.openrisc), so memory is read at the width it was
   written: no unions, no casts between pointer types. */
#pragma once

#include "chip.h"

#define REG8(a) (*(volatile u8 *)(a))
#define REG16(a) (*(volatile u16 *)(a))
#define REG32(a) (*(volatile u32 *)(a))

static inline u32 spr_read(u32 n) {
    u32 v;
    __asm__ volatile("l.mfspr %0, %1, 0" : "=r"(v) : "r"(n));
    return v;
}

static inline void spr_write(u32 n, u32 v) {
    __asm__ volatile("l.mtspr %0, %1, 0" : : "r"(n), "r"(v));
}

/* The tick timer: counts CPU cycles and restarts every period. */
static inline u32 ticks(void) { return spr_read(SPR_TICK_COUNT); }
static inline u32 tick_period(void) { return spr_read(SPR_TIMER_MODE) & 0x0FFFFFFFu; }

/* Interrupts off; the status register to put back. */
static inline u32 interrupts_off(void) {
    u32 sr = spr_read(SPR_SR);
    spr_write(SPR_SR, sr & ~SR_INTERRUPTS);
    return sr;
}

static inline u32 stack_pointer(void) {
    u32 sp;
    __asm__ volatile("l.or %0, r1, r1" : "=r"(sp));
    return sp;
}
