// e^x, and the cosine and sine of an angle, as small as the keyboard needs them. The C library's own handle every
// float there is (a sine of 10^30 brings 3 KB of tables and code); here an exponent comes from a log-probability and
// an angle from a position in the window, so a short polynomial is as good as a float holds.
#pragma once

#include <stdint.h>

// The nearest power of two is taken out (its logarithm in two parts, so little is lost to rounding) and put in the
// exponent bits; a polynomial gives the rest. Inline: the engine calls it for every position a head looks at.
static inline __attribute__((always_inline)) float ms_exp(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    int32_t twos = (int32_t)(x * 1.442695041f + (x < 0 ? -0.5f : 0.5f));
    float r = x - (float)twos * 0.693359375f + (float)twos * 2.12194440e-4f;
    float p = 1.3981999e-3f + r * 1.98756915e-4f;
    p = 4.1665795894e-2f + r * (8.3334519073e-3f + r * p);
    p = 1.0f + r * (1.0f + r * (5.0000001201e-1f + r * (1.6666665459e-1f + r * p)));
    union {
        float f;
        int32_t i;
    } u = {p};
    u.i += twos * (1 << 23);
    return u.f;
}

// The cosine and sine of an angle from 0 to a few hundred radians: the nearest quarter turn is taken off (in two
// parts, so little is lost to rounding), and a polynomial gives the rest, at most an eighth of a turn either way.
static inline void ms_cos_sin(float angle, float *cosine, float *sine) {
    int32_t quarters = (int32_t)(angle * 0.636619772f + 0.5f);
    float r = angle - (float)quarters * 1.5703125f - (float)quarters * 4.83826795e-4f, z = r * r;
    float s = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f - z * 1.9515295891e-4f));
    float c = 1 - 0.5f * z + z * z * (4.166664568e-2f + z * (-1.388731625e-3f + z * 2.443315712e-5f));
    float swapped = quarters & 1 ? s : c, other = quarters & 1 ? c : s;
    *cosine = (quarters + 1) & 2 ? -swapped : swapped;
    *sine = quarters & 2 ? -other : other;
}
