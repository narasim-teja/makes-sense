/* The far image's entry point in C: one request a call, from the stub (hp_m27f.far). The requests about the image and the
   CPU are here; the worlds' own, and what the far tick runs, are the shared program's (tiles/c/program.c). */
#include "eco_net.h"
#include "far.h"
#include "program.h"

struct far_answer far_answer;
static u32 far_ready; /* the CRC of the image that last zeroed the statics */
extern u8 __bss_start[], __bss_end[];

void *memset(void *d, int c, size_t n) {
    u8 *p = d;
    while (n--) *p++ = (u8)c;
    return d;
}

void *memcpy(void *d, const void *s, size_t n) {
    u8 *p = d;
    const u8 *q = s;
    while (n--) *p++ = *q++;
    return d;
}

/* The clock: the firmware's ms count and the tick timer's count, read consistently; ms * TICK_PERIOD + tick cycles,
   modulo 2**32. */
u32 clock_read(u32 *ms, u32 *tick) {
    do {
        *ms = REG32(MS_COUNTER);
        *tick = ticks();
    } while (REG32(MS_COUNTER) != *ms);
    return *ms * TICK_PERIOD + *tick;
}

/* One of the worlds' requests, and how deep the stack went meanwhile, kept in the report: what is below it is painted first, and
   looked for after. */
#define PAINT 0x5A17C0DEu
#define STACK_WORD (*(volatile u32 *)GRAM(ECO_REPORT_AT + 4 * ECO_R_STACK))

static void world_request(u32 asked) {
    u32 sp = stack_pointer(), low = sp - PAINT_BYTES;
    if (low < PAINT_FLOOR) low = PAINT_FLOOR;
    for (u32 a = low; a < sp - 64; a += 4) REG32(a) = PAINT;
    program_request(asked);
    u32 a = low;
    while (a < sp - 64 && REG32(a) == PAINT) a += 4;
    if (sp - a > STACK_WORD) STACK_WORD = sp - a;
}

/* The first call of an image. RAM outlasts a soft power cycle, so it may hold an older image's world, its places moved: that world is
   forgotten, and nothing the image started runs on. */
static void begin(u32 crc) {
    memset(__bss_start, 0, (size_t)(__bss_end - __bss_start));
    program_forget();
    REG32(FAR_TICK) = 0;
    REG32(GRID_AUTO) = 0;
    far_ready = crc;
}

void far_main(u32 request) {
    u32 crc = REG32(FAR_AT + 12);
    if (far_ready != crc) {
        begin(crc);
        if (request == REQUEST_TICK) return; /* it was the older image's; what a computer asks is answered */
    }
    crumb(1);
    far_answer.cycles = 0;
    far_answer.sum = 0;
    switch (request) {
    case REQUEST_ABOUT:
        far_answer.cycles = REG32(FAR_AT + 8);
        far_answer.sum = REG32(FAR_AT + 12);
        break;
    case REQUEST_SELFTEST: {
        u32 start = ticks();
        far_answer.cycles = selftest(mailbox_cycles());
        u32 now = ticks();
        far_answer.sum = now >= start ? now - start : now + tick_period() - start; /* it takes less than a period */
        break;
    }
    case REQUEST_TICK: program_tick(); break;
    case REQUEST_ECO: world_request(mailbox_cycles()); break;
    default: break;
    }
    crumb(0);
}
