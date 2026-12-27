/* The arithmetic of tiles.integer in C, for eco_net.c: reading the blob in flash, shifts and bounds, the log-domain draws, the
   step's hash. */
#pragma once
#include "hash3.h"

static u32 bw(u32 off) { return *(volatile const u32 *)BLOB(off); }
static s32 bh(u32 off) { return *(volatile const s16 *)BLOB(off); }
static s32 bhu(u32 off) { return *(volatile const u16 *)BLOB(off); }

static void load(u32 ram, u32 off, u32 n) {
    for (u32 k = 0; k < n; k += 4) *(volatile u32 *)GRAM(ram + k) = bw(off + k);
}

static s32 rshift(s32 x, s32 r) { return r > 0 ? (x + (1 << (r - 1))) >> r : (s32)((u32)x << (u32)(-r)); }
static s32 clamp(s32 v, s32 lo, s32 hi) { return v < lo ? lo : v > hi ? hi : v; }
static s32 mx(s32 a, s32 b) { return a > b ? a : b; }
static s32 mn(s32 a, s32 b) { return a < b ? a : b; }

/* a table at d (>= 0, at 2**LQ), linearly interpolated, 0 past its end (tiles.integer.lookup) */
static s32 lookup(u32 off, s32 d) {
    u32 j = (u32)d >> (ECO_LQ - ECO_TABLE_STEP_BITS);
    if (j >= ECO_TABLE_LEN) return 0;
    s32 lo = bhu(off + 2 * j), hi = bhu(off + 2 * j + 2);
    u32 mask = (1u << (ECO_LQ - ECO_TABLE_STEP_BITS)) - 1;
    return lo + (((hi - lo) * (s32)((u32)d & mask)) >> (ECO_LQ - ECO_TABLE_STEP_BITS));
}

static s32 lse2(s32 a, s32 b) { return mx(a, b) + lookup(ECO_OFF_SOFTPLUS, a > b ? a - b : b - a); }

/* log(u / 2**24) at 2**LQ (tiles.integer.ilog) */
static s32 ilog(u32 u) {
    if (u == 0) return -ECO_BOUND;
    u32 n = 31;
    while (!(u >> n)) n--;
    u32 mant = n <= 23 ? u << (23 - n) : u >> (n - 23);
    u32 j = (mant >> 15) - 256;
    s32 lo = bhu(ECO_OFF_LOG + 2 * j), hi = bhu(ECO_OFF_LOG + 2 * (j + 1 > 256 ? 256 : j + 1));
    return ((s32)n - 24) * ECO_LN2 + lo + (((hi - lo) * (s32)(mant & 0x7FFF)) >> 15);
}

/* the class a 24-bit draw picks from logits with the prior shift applied (tiles.integer.decide) */
static u32 decide(const s32 *z, u32 n, u32 u) {
    s32 pre[ECO_KINDS], suf[ECO_KINDS];
    pre[0] = z[0];
    for (u32 k = 1; k < n; k++) pre[k] = lse2(pre[k - 1], z[k]);
    suf[n - 1] = z[n - 1];
    for (u32 k = n - 1; k-- > 0;) suf[k] = lse2(z[k], suf[k + 1]);
    s32 lu = ilog(u), l1u = ilog((1 << ECO_Q) - u);
    u32 cls = 0;
    for (u32 k = 0; k + 1 < n; k++) {
        s32 a = pre[k], b = suf[k + 1], d = a > b ? a - b : b - a;
        s32 tail = -d - lookup(ECO_OFF_SOFTPLUS, d);
        if (!(a <= b ? tail < lu : tail > l1u)) break;
        cls++;
    }
    return cls;
}

/* a draw: the top 24 bits of the hash of (seed, step, index) (tiles.ecosystem.noise) */
static u32 draw24(u32 seed, u32 t, u32 i) { return hash3(seed, t, i) >> 8; }
