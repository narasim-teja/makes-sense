/* Functions for test_gcc.py: each one is checked against Python in the emulator. */

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef signed char s8;
typedef short s16;
typedef int s32;
typedef __SIZE_TYPE__ size_t;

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

s32 tdiv(s32 a, s32 b) { return a / b; }
s32 tmod(s32 a, s32 b) { return a % b; }
u32 udiv(u32 a, u32 b) { return a / b; }

u32 compares(s32 a, s32 b) {
    u32 ua = (u32)a, ub = (u32)b;
    return (u32)(a < b) | (u32)(a <= b) << 1 | (u32)(a > b) << 2 | (u32)(a >= b) << 3 |
           (u32)(a == b) << 4 | (u32)(a != b) << 5 | (u32)(ua < ub) << 6 |
           (u32)(ua <= ub) << 7 | (u32)(ua > ub) << 8 | (u32)(ua >= ub) << 9;
}

u32 compares_const(s32 a) {
    u32 u = (u32)a;
    return (u32)(a < -5) | (u32)(a >= 100) << 1 | (u32)(u < 7u) << 2 | (u32)(u >= 70000u) << 3 |
           (u32)(a > 32767) << 4 | (u32)(a < -32768) << 5 | (u32)(u <= 0xFFFFu) << 6 |
           (u32)(a != 0) << 7;
}

u32 shifts(u32 a, u32 n) { return (a << n) ^ (a >> n) ^ (u32)((s32)a >> n); }

s32 extend(s32 a) { return (s8)a + (u8)a + (s16)a + (u16)a; }

u32 isqrt(u32 x) {
    u32 r = 0, bit = 1u << 30;
    while (bit > x) bit >>= 2;
    while (bit) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

u32 fib(u32 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

void sort(s32 *a, int n) {
    for (int i = 1; i < n; i++) {
        s32 x = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > x) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = x;
    }
}

static const u32 WORDS[4] = {0x01020304u, 0xDEADBEEFu, 7u, 0x80000000u};
static const u16 HALVES[3] = {1, 0xFFFF, 0x1234};
static const char GREETING[] = "hello";

u32 tables(u32 i, u32 j) { return WORDS[i] + HALVES[j] + (u8)GREETING[i]; }

struct item {
    u8 small;
    u16 middle;
    u32 large;
};

void structs_fill(struct item *s, int n) {
    for (int i = 0; i < n; i++) {
        s[i].small = (u8)(i * 3);
        s[i].middle = (u16)(i * 1000);
        s[i].large = (u32)i * 100000u;
    }
}

u32 structs_sum(const struct item *s, int n) {
    u32 t = 0;
    for (int i = 0; i < n; i++) t += s[i].small + s[i].middle + s[i].large;
    return t;
}

u32 copy_then_sum(const u8 *src, int n) {
    u8 buf[64];
    memset(buf, 0, sizeof buf);
    memcpy(buf, src, (size_t)n);
    u32 t = 0;
    for (int i = 0; i < n; i++) t += buf[i];
    return t;
}

u32 pun(const u32 *p) { return ((const u8 *)p)[0]; }
