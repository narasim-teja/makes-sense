#include "model.h"

#include <math.h>
#ifdef __ARM_FEATURE_SIMD32
#include <arm_acle.h>
#endif
#include <string.h>

// The largest shape this build can run; the working memory is sized from these.
#ifndef MS_MAX_WIDTH
#    define MS_MAX_WIDTH 24
#endif
#ifndef MS_MAX_LAYERS
#    define MS_MAX_LAYERS 5
#endif
#ifndef MS_MAX_HIDDEN
#    define MS_MAX_HIDDEN 64
#endif

// A table in the packed model: one step (what a unit is worth), then signed bytes.
typedef struct {
    float step;
    const int8_t *numbers;
} table_t;

enum { Q, K, V, O, GATE, UP, DOWN, LINEARS };

typedef struct {
    table_t attention_norm, mlp_norm, linear[LINEARS];
} layer_t;

static uint8_t width, layers, heads, hidden, head_size, length;
static float shrink;                    // one over the root of a head's size: what a look's score is scaled by
static float turn[MS_MAX_WIDTH / 2];    // RoPE: how fast each pair of a head turns per position
static table_t symbols, final_norm;     // `symbols` is also the output layer (tied)
static layer_t stack[MS_MAX_LAYERS];

// What each symbol left for later ones, per layer: its key and value, as 16-bit numbers and a scale.
static int16_t keys[MS_MAX_LAYERS][MS_CONTEXT][MS_MAX_WIDTH] __attribute__((aligned(4)));
static int16_t values[MS_MAX_LAYERS][MS_CONTEXT][MS_MAX_WIDTH];
static float key_scale[MS_MAX_LAYERS][MS_CONTEXT], value_scale[MS_MAX_LAYERS][MS_CONTEXT];

static const uint8_t *take(const uint8_t *at, table_t *table, uint32_t count) {
    memcpy(&table->step, at, 4);
    table->numbers = (const int8_t *)(at + 4);
    return at + 4 + count;
}

static void shape(uint8_t i, uint16_t *inputs, uint16_t *outputs) {
    *inputs = i == DOWN ? hidden : width;
    *outputs = i == GATE || i == UP ? hidden : width;
}

bool ms_open(const uint8_t *packed) {
    if (memcmp(packed, "MKS1", 4)) return false;
    if ((uintptr_t)packed % 4) return false;  // every table starts 4-aligned when the model does: multiply reads words
    width = packed[5], layers = packed[6], heads = packed[7], hidden = packed[8];
    if (packed[4] != MS_SYMBOLS || packed[9] != MS_CONTEXT) return false;
    if (width > MS_MAX_WIDTH || layers > MS_MAX_LAYERS || hidden > MS_MAX_HIDDEN) return false;
    if (!heads || width % heads || (width / heads) % 2) return false;
    float theta;
    memcpy(&theta, packed + 12, 4);
    const uint8_t *at = packed + 16;
    at = take(at, &symbols, (uint32_t)MS_SYMBOLS * width);
    for (uint8_t l = 0; l < layers; l++) {
        at = take(at, &stack[l].attention_norm, width);
        for (uint8_t i = Q; i <= O; i++) at = take(at, &stack[l].linear[i], (uint32_t)width * width);
        at = take(at, &stack[l].mlp_norm, width);
        for (uint8_t i = GATE; i <= DOWN; i++) {
            uint16_t inputs, outputs;
            shape(i, &inputs, &outputs);
            at = take(at, &stack[l].linear[i], (uint32_t)inputs * outputs);
        }
    }
    take(at, &final_norm, width);
    head_size = width / heads;
    shrink = 1 / sqrtf(head_size);
    for (uint8_t j = 0; j < head_size / 2; j++) turn[j] = powf(theta, -2.0f * j / head_size);
    length = 0;
    return true;
}

uint8_t ms_length(void) {
    return length;
}

void ms_truncate(uint8_t keep) {
    ms_cancel();
    if (keep < length) length = keep;
}

// out = x scaled to unit mean square, times the gains (RMSNorm).
static void normalize(const table_t *gain, const float *x, float *out) {
    float squares = 0;
    for (uint8_t i = 0; i < width; i++) squares += x[i] * x[i];
    float scale = 1 / sqrtf(squares / width + 1e-6f);
    for (uint8_t i = 0; i < width; i++) out[i] = x[i] * scale * (gain->step * gain->numbers[i]);
}

// out = weights x x, weights stored a row per output. x is rounded to 16 bits under one scale, so the sums are integer
// multiply-adds: on a Cortex-M4 two per instruction (SXTB16 spreads four weight bytes into two pairs, SMLAD adds the
// two products), elsewhere the same integers in plain C, so a computer gets the keyboard's numbers exactly.
static int16_t xq[MS_MAX_HIDDEN] __attribute__((aligned(4)));
typedef uint32_t __attribute__((may_alias)) word_t;  // four weight bytes as one load (ms_open checks alignment)  // x in the order SXTB16 pairs it: 0 2 1 3, 4 6 5 7...

static int16_t round16(float v) {
    return (int16_t)(v + (v < 0 ? -0.5f : 0.5f));
}

static void multiply(const table_t *weights, const float *x, float *out, uint16_t inputs, uint16_t outputs) {
    float largest = 1e-12f;
    for (uint16_t i = 0; i < inputs; i++) {
        float size = fabsf(x[i]);
        if (size > largest) largest = size;
    }
    float to = 32767.0f / largest, scale = weights->step * largest / 32767.0f;
    for (uint16_t i = 0; i < inputs; i += 4) {
        xq[i] = round16(x[i] * to), xq[i + 1] = round16(x[i + 2] * to);
        xq[i + 2] = round16(x[i + 1] * to), xq[i + 3] = round16(x[i + 3] * to);
    }
    const int8_t *row = weights->numbers;
    for (uint16_t o = 0; o < outputs; o++, row += inputs) {
        int32_t sum = 0;
#ifdef __ARM_FEATURE_SIMD32
        const uint32_t *pairs = (const uint32_t *)xq;
        const word_t *fours = (const word_t *)row;
        for (unsigned i = 0; i < inputs / 4u; i++, pairs += 2) {
            uint32_t four = fours[i];
            sum = __smlad(__sxtb16(four), pairs[0], sum);
            sum = __smlad(__sxtb16(__ror(four, 8)), pairs[1], sum);
        }
#else
        for (uint16_t i = 0; i < inputs; i += 4) {
            sum += row[i] * xq[i] + row[i + 2] * xq[i + 1] + row[i + 1] * xq[i + 2] + row[i + 3] * xq[i + 3];
        }
#endif
        out[o] = (float)sum * scale;
    }
}

// Turn each head's pairs (i, i + half) by the angle of the position being read (RoPE, as Hugging Face's Llama pairs
// them). The angles depend only on the position, so ms_begin works out their cosines and sines once a step.
static float turn_cos[MS_MAX_WIDTH / 2], turn_sin[MS_MAX_WIDTH / 2];

static void rotate(float *v) {
    uint8_t half = head_size / 2;
    for (uint8_t h = 0; h < heads; h++) {
        float *head = v + h * head_size;
        for (uint8_t j = 0; j < half; j++) {
            float c = turn_cos[j], s = turn_sin[j], a = head[j], b = head[j + half];
            head[j] = a * c - b * s;
            head[j + half] = b * c + a * s;
        }
    }
}

// Keep `v` as 16-bit numbers and the scale they are in.
static void keep(const float *v, int16_t *out, float *scale) {
    float largest = 1e-12f;
    for (uint8_t i = 0; i < width; i++) {
        float size = fabsf(v[i]);
        if (size > largest) largest = size;
    }
    *scale = largest / 32767.0f;
    for (uint8_t i = 0; i < width; i++) {
        float n = v[i] / *scale;
        out[i] = (int16_t)(n + (n < 0 ? -0.5f : 0.5f));
    }
}

// e^x without a library call: 2^(x log2 e), a degree-5 polynomial on the fraction and the integer part put in the
// exponent bits. Relative error about 2e-7, inside float rounding for what the engine does with it.
static inline __attribute__((always_inline)) float fast_exp(float x) {
    float t = x * 1.4426950409f;
    if (t < -126.0f) return 0.0f;
    if (t > 127.0f) t = 127.0f;
    int32_t whole = (int32_t)t;  // toward zero; one less below zero, so f is in [0, 1)
    if ((float)whole > t) whole--;
    float f = t - (float)whole;
    float p = 1.0f + f * (0.69314718f + f * (0.24022652f + f * (0.05550411f + f * (0.00961813f + f * 0.00133336f))));
    union {
        float f;
        int32_t i;
    } u = {p};
    u.i += whole * (1 << 23);
    return u.f;
}

static float silu(float x) {
    return x / (1 + fast_exp(-x));
}

#ifdef MS_PROFILE
// Cycles spent in each part of a step, for a board's Fn + Y: norm, q/k/v, rope, keep, attention (with o), mlp
// in and out, silu, output. ms_cycles() is the board's cycle counter.
uint32_t ms_profile[8];
extern uint32_t ms_cycles(void);
#define PROFILE_START() uint32_t profile_at = ms_cycles()
#define PROFILE(i) (ms_profile[i] += ms_cycles() - profile_at, profile_at = ms_cycles())
#else
#define PROFILE_START() (void)0
#define PROFILE(i) (void)0
#endif

// A step in progress: ms_part runs one layer of it at a time, so a keyboard can scan its keys between layers.
// Static, not on the stack: the keyboard's main stack is small.
static float x[MS_MAX_WIDTH], h[MS_MAX_WIDTH], q[MS_MAX_WIDTH], k[MS_MAX_WIDTH], v[MS_MAX_WIDTH];
static float mixed[MS_MAX_WIDTH], part[MS_MAX_WIDTH], gate[MS_MAX_HIDDEN], up[MS_MAX_HIDDEN];
static float weights[MS_CONTEXT];
static float *step_next;
static uint8_t at, l;
static bool busy;

void ms_begin(uint8_t symbol, float next[MS_SYMBOLS]) {
    at = length++, l = 0, busy = true, step_next = next;
    for (uint8_t j = 0; j < head_size / 2; j++) {
        float angle = at * turn[j];
        turn_cos[j] = cosf(angle), turn_sin[j] = sinf(angle);
    }
    for (uint8_t i = 0; i < width; i++) x[i] = symbols.step * symbols.numbers[symbol * width + i];
}

bool ms_busy(void) {
    return busy;
}

void ms_cancel(void) {
    if (busy) length = at, busy = false;
}

bool ms_part(void) {
    if (l < layers) {
        const layer_t *layer = &stack[l];
        PROFILE_START();
        // Look back: each head mixes what earlier symbols left, by how well its query matches their keys.
        normalize(&layer->attention_norm, x, h);
        PROFILE(0);
        multiply(&layer->linear[Q], h, q, width, width);
        multiply(&layer->linear[K], h, k, width, width);
        multiply(&layer->linear[V], h, v, width, width);
        PROFILE(1);
        rotate(q);
        rotate(k);
        PROFILE(2);
        keep(k, keys[l][at], &key_scale[l][at]);
        keep(v, values[l][at], &value_scale[l][at]);
        PROFILE(3);
        // q in 16 bits under one scale: a head's look at a position is integer multiply-adds (pairs on the chip).
        // Each pair is summed on its own: two products of 16-bit numbers fit an int32, three would not.
        static int16_t qq[MS_MAX_WIDTH] __attribute__((aligned(4)));
        float q_largest = 1e-12f;
        for (unsigned i = 0; i < width; i++) q_largest = fabsf(q[i]) > q_largest ? fabsf(q[i]) : q_largest;
        float q_to = 32767.0f / q_largest, look = shrink * q_largest / 32767.0f;
        for (unsigned i = 0; i < width; i++) qq[i] = round16(q[i] * q_to);
        for (unsigned head = 0; head < heads; head++) {
            unsigned from = head * head_size;
            float best = -1e30f, total = 0;
            for (unsigned t = 0; t <= at; t++) {
                const int16_t *key = &keys[l][t][from];
                float dot = 0;
#ifdef __ARM_FEATURE_SIMD32
                const uint32_t *a = (const uint32_t *)&qq[from], *b = (const uint32_t *)key;
                for (unsigned i = 0; i < head_size / 2u; i++) dot += (float)(int32_t)__smlad(a[i], b[i], 0);
#else
                for (unsigned i = 0; i < head_size; i += 2) {
                    dot += (float)(qq[from + i] * key[i] + qq[from + i + 1] * key[i + 1]);
                }
#endif
                weights[t] = dot * key_scale[l][t] * look;
                if (weights[t] > best) best = weights[t];
            }
            for (unsigned t = 0; t <= at; t++) total += weights[t] = fast_exp(weights[t] - best);
#ifdef MS_SCOPE
            ms_scope_looked(l, head, weights, (uint8_t)(at + 1));
#endif
            float sum[MS_MAX_WIDTH];
            for (unsigned t = 0; t <= at; t++) {
                float w = weights[t] * value_scale[l][t];
                const int16_t *value = &values[l][t][from];
                if (t == 0) {  // set, not zeroed first: a zeroing loop becomes a memset call
                    for (unsigned i = 0; i < head_size; i++) sum[i] = w * value[i];
                } else {
                    for (unsigned i = 0; i < head_size; i++) sum[i] += w * value[i];
                }
            }
            float per = 1 / total;
            for (unsigned i = 0; i < head_size; i++) mixed[from + i] = sum[i] * per;
        }
        PROFILE(4);
        multiply(&layer->linear[O], mixed, part, width, width);
        for (uint8_t i = 0; i < width; i++) x[i] += part[i];
        PROFILE(1);
        // Think: gate and widen, bend (SiLU), narrow.
        normalize(&layer->mlp_norm, x, h);
        multiply(&layer->linear[GATE], h, gate, width, hidden);
        multiply(&layer->linear[UP], h, up, width, hidden);
        PROFILE(5);
        for (uint8_t i = 0; i < hidden; i++) gate[i] = silu(gate[i]) * up[i];
        PROFILE(6);
        multiply(&layer->linear[DOWN], gate, part, hidden, width);
        for (uint8_t i = 0; i < width; i++) x[i] += part[i];
        PROFILE(5);
        l++;
        return false;
    }
    float *next = step_next;
    PROFILE_START();
    // Score every symbol against the final state, then turn the scores into log-probabilities.
    normalize(&final_norm, x, h);
    multiply(&symbols, h, next, width, MS_SYMBOLS);
    float best = -1e30f, total = 0;
    for (uint8_t s = 0; s < MS_SYMBOLS; s++) {
        if (next[s] > best) best = next[s];
    }
    for (uint8_t s = 0; s < MS_SYMBOLS; s++) total += fast_exp(next[s] - best);
    float shift = best + logf(total);
    for (uint8_t s = 0; s < MS_SYMBOLS; s++) next[s] -= shift;
    PROFILE(7);
    busy = false;
    return true;
}

void ms_step(uint8_t symbol, float next[MS_SYMBOLS]) {
    ms_begin(symbol, next);
    while (!ms_part()) {
    }
}
