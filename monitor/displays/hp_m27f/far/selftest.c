/* The CPU, checked against its model: a battery of what GCC emits for this chip, hashed.
   A computer runs the same request in the emulator; on the chip it must give the same hash, or
   some instruction does not do on silicon what aeon.semantics says it does. */
#include "far.h"

static u32 mix(u32 h, u32 x) { return (h ^ x) * 0x01000193u; }

static u32 descend(u32 n, u32 x) { return n == 0 ? x : descend(n - 1, x * 3u + n) ^ n; }

u32 selftest(u32 seed) {
    u32 h = 2166136261u, x = seed | 1u;
    u8 bytes[16];
    s16 halves[16];
    u32 words[8];
    memset(bytes, 0, sizeof bytes);
    memset(halves, 0, sizeof halves);
    memset(words, 0, sizeof words);
    for (u32 i = 0; i < 64; i++) {
        x = x * 1103515245u + 12345u;
        s32 a = (s32)x, b = (s32)(x >> 7) | 1;
        h = mix(h, (u32)(a / b));
        h = mix(h, (u32)(a % b));
        h = mix(h, x / ((x >> 3) | 1u));
        h = mix(h, (u32)(a < -32768) | (u32)(a >= 100) << 1 | (u32)(x < 7u) << 2 |
                       (u32)(x >= 70000u) << 3 | (u32)(a > b) << 4 | (u32)(x <= (u32)b) << 5);
        h = mix(h, (u32)((s8)a + (u8)a + (s16)a + (u16)a));
        h = mix(h, x << (i & 31));
        h = mix(h, (u32)(a >> (i & 31)));
        h = mix(h, x >> (i & 31));
        bytes[i & 15] = (u8)x;
        halves[i & 15] = (s16)a;
        words[i & 7] ^= x;
        h = mix(h, bytes[(i * 7) & 15] + (u32)halves[(i * 5) & 15] + words[(i * 3) & 7]);
        h = mix(h, descend(i & 7, x));
    }
    return h;
}
