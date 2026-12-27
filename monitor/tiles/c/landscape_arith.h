/* The picture's arithmetic (tiles.landscape, tiles.light) for worlds.c and the files beside it: bounds, exact divisions, the
   land's hash and noise. Each includes it once, after chip.h and `#define MEMOS n`, the noise lattices it remembers (0: none). */
#pragma once
#include "hash3.h"

#define SHARED static __attribute__((unused)) /* a file need not use all of these headers */
#define ONE ((s32)1 << LANDSCAPE_Q)
#define I(n) LANDSCAPE_I_##n
/* chip.h's constants are unsigned: every one that meets a signed number goes through SV */
#define SV(n) ((s32)(LANDSCAPE_##n))
#define W SV(W)
#define H SV(H)
#define OFF SV(OFF)
#define NONE 0xFF

SHARED s32 iabs(s32 v) { return v < 0 ? -v : v; }
SHARED s32 imin(s32 a, s32 b) { return a < b ? a : b; }
SHARED s32 imax(s32 a, s32 b) { return a > b ? a : b; }
SHARED s32 clampi(s32 v, s32 lo, s32 hi) { return v < lo ? lo : v > hi ? hi : v; }
SHARED s32 div6(s32 n) { return (n * 43691) >> 18; } /* n / 6, exact for 0 <= n < 8192 */
/* where a pixel is in the repeating texture tile (tiles.landscape.TEX_W x TEX_H): x mod TEX_W for -768 <= x < 768,
   y mod TEX_H for 0 <= y < 300, by exact multiply-shifts (no divider) */
#define TEX_WR ((65536 + SV(TEX_W) - 1) / SV(TEX_W))
#define TEX_HR ((65536 + SV(TEX_H) - 1) / SV(TEX_H))
SHARED s32 tex_x(s32 x) {
    s32 n = x + 32 * SV(TEX_W);
    return n - SV(TEX_W) * ((n * TEX_WR) >> 16);
}
SHARED s32 tex_y(s32 y) { return y - SV(TEX_H) * ((y * TEX_HR) >> 16); }
SHARED s32 div9(s32 n) { return (n * 29128) >> 18; } /* n / 9, exact for 0 <= n < 4700 */

SHARED s32 noise(u32 seed, u32 layer, s32 u, u32 p) {
    s32 i = u >> p, f = u & ((1 << p) - 1);
    s32 a = (s32)(hash3(seed, layer, (u32)i) >> 24), b = (s32)(hash3(seed, layer, (u32)(i + 1)) >> 24);
    return a + (((b - a) * f) >> p);
}

/* noise along u with its last lattice point remembered: neighbouring pixels mostly share it (the same values) */
struct memo { s32 i; u8 a, b; };
#if MEMOS
static struct memo memos[MEMOS];
#endif
SHARED s32 noise_memo(struct memo *m, u32 seed, u32 layer, s32 u, u32 p) {
    s32 i = u >> p, f = u & ((1 << p) - 1);
    if (i != m->i) {
        m->i = i;
        m->a = (u8)(hash3(seed, layer, (u32)i) >> 24), m->b = (u8)(hash3(seed, layer, (u32)(i + 1)) >> 24);
    }
    return m->a + (((m->b - m->a) * f) >> p);
}

SHARED s32 bayer4(s32 x, s32 y) { return ((x ^ y) & 1) << 3 | (y & 1) << 2 | ((x ^ y) >> 1 & 1) << 1 | (y >> 1 & 1); } /* tiles.landscape.BAYER4 */


SHARED u32 mix(u32 h, s32 w) { return (h ^ (u32)w) * 0x01000193u ^ h >> 15; }
