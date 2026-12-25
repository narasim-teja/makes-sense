// The keyboard for a web page: the firmware's own C (keyboard/, engine/model.c) and the desk it types into
// (keyboard/desk.c), built as WebAssembly, behind plain functions the page calls (src/keyboard.ts).
//
// The engine is included, not linked, so this file can read what it holds for the drawing: each layer's weights,
// and the key and value it keeps for a position. With MS_SCOPE defined the engine reports each head's attention as
// it reads a symbol; the keyboard's trace says which reads were of the last typed character (its "light" event comes
// right after one), and only those are kept, since a suggestion or a fix steps past the typed text and takes it back.
//
// No stdio or clock: the module imports nothing.
#include "../../firmware/engine/model.c"

#include <stdlib.h>

#include "desk.h"
#include "keyboard.h"

#define EXPORT(name) __attribute__((export_name(#name)))
#define TRACE_RING 64

EXPORT(web_alloc) void *web_alloc(uint32_t bytes) {
    return malloc(bytes);
}

EXPORT(web_open) bool web_open(const uint8_t *model, const uint8_t *words, const uint8_t *guard) {
    desk_clear();
    return kb_open(model, words, guard);
}

// --- Keys, work and the desk.

EXPORT(web_char) int web_char(char c, uint32_t now) {
    return desk_char(c, now);
}

EXPORT(web_key) int web_key(int key, uint32_t now) {
    return desk_key((desk_key_t)key, now);
}

static uint32_t steps;  // model steps taken, look-aheads included

// One call of kb_work; returns how many model steps it took (0 or 1).
EXPORT(web_work) uint32_t web_work(uint32_t now) {
    uint32_t before = steps;
    desk_work(now, 1);
    return steps - before;
}

EXPORT(web_steps) uint32_t web_steps(void) {
    return steps;
}

EXPORT(web_set_mode) void web_set_mode(int mode) {
    kb_set_mode((kb_mode_t)mode);
}

EXPORT(web_text) const char *web_text(void) {
    return desk_text();
}

EXPORT(web_length) uint32_t web_length(void) {
    return desk_length();
}

EXPORT(web_selection) uint32_t web_selection(void) {
    return desk_selection();
}

EXPORT(web_typed_by_keyboard) const uint8_t *web_typed_by_keyboard(void) {
    return desk_typed_by_keyboard();
}

EXPORT(web_showing) bool web_showing(void) {
    return kb_showing();
}

EXPORT(web_offering) bool web_offering(void) {
    return kb_offering();
}

EXPORT(web_holding) bool web_holding(void) {
    return kb_holding();
}

EXPORT(web_pause_ms) uint32_t web_pause_ms(void) {
    return KB_PAUSE_MS;
}

EXPORT(web_hold_ms) uint32_t web_hold_ms(void) {
    return KB_HOLD_MS;
}

EXPORT(web_fix_at) float web_fix_at(void) {
    return KB_FIX_AT;
}

static uint8_t top_letters[3];
static float top_chances[3];
static uint8_t top_levels[3];

// The likeliest next letters (0 for a), up to three; web_light_letters, web_light_chances and
// web_light_levels (how bright each is lit, up to 255) hold them.
EXPORT(web_light) uint32_t web_light(void) {
    uint8_t count = kb_light_top(top_letters, top_chances);
    for (uint8_t i = 0; i < count; i++) top_levels[i] = kb_light_level(top_chances[i]);
    return count;
}

EXPORT(web_light_letters) const uint8_t *web_light_letters(void) {
    return top_letters;
}

EXPORT(web_light_chances) const float *web_light_chances(void) {
    return top_chances;
}

EXPORT(web_light_levels) const uint8_t *web_light_levels(void) {
    return top_levels;
}

// --- The model's shape and weights.

EXPORT(web_width) uint32_t web_width(void) {
    return width;
}

EXPORT(web_symbols) uint32_t web_symbols(void) {
    return MS_SYMBOLS;
}

EXPORT(web_layers) uint32_t web_layers(void) {
    return layers;
}

EXPORT(web_heads) uint32_t web_heads(void) {
    return heads;
}

static int8_t layer_weights[4 * MS_MAX_WIDTH * MS_MAX_WIDTH + 3 * MS_MAX_WIDTH * MS_MAX_HIDDEN];
static uint32_t layer_weights_count;

// Every weight of a layer's seven tables (Q, K, V, O, gate, up, down), one after another: web_layer_weights_count()
// signed bytes, each worth its table's step.
EXPORT(web_layer_weights) const int8_t *web_layer_weights(uint8_t layer) {
    layer_weights_count = 0;
    for (uint8_t i = Q; i < LINEARS; i++) {
        uint16_t inputs, outputs;
        shape(i, &inputs, &outputs);
        memcpy(layer_weights + layer_weights_count, stack[layer].linear[i].numbers, (uint32_t)inputs * outputs);
        layer_weights_count += (uint32_t)inputs * outputs;
    }
    return layer_weights;
}

EXPORT(web_layer_weights_count) uint32_t web_layer_weights_count(void) {
    return layer_weights_count;
}

// The symbol table (each symbol's row, which is also how the output scores it): web_symbols() x web_width() bytes.
EXPORT(web_symbol_weights) const int8_t *web_symbol_weights(void) {
    return symbols.numbers;
}

// --- What the model did with the last typed character.

static float looking[MS_MAX_LAYERS][MS_CONTEXT];  // the step being read: each layer's shares, averaged over heads
static float looked[MS_MAX_LAYERS][MS_CONTEXT];   // the same, for the last read of a typed character
static float kept[MS_MAX_LAYERS][2 * MS_MAX_WIDTH];
static char read_chars[MS_CONTEXT];  // the character at each position of that read, 0 for <s>
static uint32_t looked_count;

void ms_scope_looked(uint8_t layer, uint8_t head, const float *weights, uint8_t count) {
    if (layer == 0 && head == 0) steps++;
    float total = 0;
    for (uint8_t t = 0; t < count; t++) total += weights[t];
    for (uint8_t t = 0; t < count; t++) {
        float share = weights[t] / total / heads;
        looking[layer][t] = head ? looking[layer][t] + share : share;
    }
}

// The characters the engine holds, read back from the end of the desk's text before any selection as the keyboard
// reads its line: '<' and '>' dropped, a run of spaces one symbol. What is left at the front is <s>.
static void name_positions(uint32_t count) {
    const char *text = desk_text();
    int32_t i = (int32_t)desk_length() - desk_selection() - 1;
    int32_t at = (int32_t)count - 1;
    char after = 0;
    memset(read_chars, 0, sizeof read_chars);
    for (; i >= 0 && at >= 0 && text[i] != '\n'; i--) {
        char c = text[i];
        if (c == '<' || c == '>') continue;
        if (c == ' ' && after == ' ') at++;  // folded into this one
        read_chars[at--] = c;
        after = c;
    }
}

static void keep_scope(void) {
    uint8_t at = length - 1;
    looked_count = length;
    for (uint8_t l = 0; l < layers; l++) {
        memcpy(looked[l], looking[l], length * sizeof(float));
        for (uint8_t i = 0; i < width; i++) {
            kept[l][i] = keys[l][at][i] * key_scale[l][at];
            kept[l][width + i] = values[l][at][i] * value_scale[l][at];
        }
    }
    name_positions(looked_count);
}

// How many positions the last read of a typed character saw (0 for none since the line began).
EXPORT(web_scope_count) uint32_t web_scope_count(void) {
    return looked_count;
}

// A layer's attention over those positions, averaged over its heads: web_scope_count() shares adding up to 1.
EXPORT(web_scope_looks) const float *web_scope_looks(uint8_t layer) {
    return looked[layer];
}

// What a layer kept for that character: its key, then its value (2 x web_width() numbers).
EXPORT(web_scope_kept) const float *web_scope_kept(uint8_t layer) {
    return kept[layer];
}

EXPORT(web_scope_chars) const char *web_scope_chars(void) {
    return read_chars;
}

// --- The keyboard's trace, kept for the page to read.

typedef struct {
    char event[16];
    char detail[56];
    int32_t a, b;
    uint32_t steps;  // model steps taken when it was traced
} trace_t;

static trace_t ring[TRACE_RING];
static uint8_t ring_head, ring_count;

void kb_trace(const char *event, const char *detail, int32_t a, int32_t b) {
    if (!strcmp(event, "light")) keep_scope();
    if (!strncmp(event, "line-", 5)) looked_count = 0;
    if (ring_count == TRACE_RING) ring_head = (ring_head + 1) % TRACE_RING, ring_count--;
    trace_t *entry = &ring[(ring_head + ring_count++) % TRACE_RING];
    strncpy(entry->event, event, sizeof entry->event - 1);
    entry->event[sizeof entry->event - 1] = 0;
    strncpy(entry->detail, detail, sizeof entry->detail - 1);
    entry->detail[sizeof entry->detail - 1] = 0;
    entry->a = a, entry->b = b, entry->steps = steps;
}

// The oldest entry not yet taken, or null: event (16 bytes), detail (56), then a, b and steps (32 bits each).
EXPORT(web_trace_take) const trace_t *web_trace_take(void) {
    if (!ring_count) return 0;
    const trace_t *entry = &ring[ring_head];
    ring_head = (ring_head + 1) % TRACE_RING, ring_count--;
    return entry;
}
