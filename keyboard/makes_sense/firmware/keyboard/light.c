#include "light.h"

#include <math.h>
#include <string.h>

#include "keyboard.h"
#include "symbols.h"
#include "view.h"

static float letters[26];

void kb_light(float out[26]) {
    memcpy(out, letters, sizeof letters);
}

uint8_t kb_light_top(uint8_t letter[3], float chance[3]) {
    uint8_t n = 0;
    for (uint8_t i = 0; i < 26; i++) {
        if (letters[i] <= 0) continue;
        uint8_t at = n < 3 ? n++ : 3;  // 3: below the third, dropped unless it climbs
        for (; at > 0 && letters[i] > chance[at - 1]; at--) {
            if (at < 3) letter[at] = letter[at - 1], chance[at] = chance[at - 1];
        }
        if (at < 3) letter[at] = i, chance[at] = letters[i];
    }
    return n;
}

uint8_t kb_light_level(float chance) {
    return (uint8_t)(48 + 207 * sqrtf(chance));
}

static void trace(void) {
    uint8_t top[3];
    float chance[3];
    uint8_t n = kb_light_top(top, chance);
    char shown[4] = {0};
    for (uint8_t r = 0; r < n; r++) shown[r] = (char)('a' + top[r]);
    kb_trace("light", shown, n ? (int32_t)(100 * chance[0]) : 0, n > 1 ? (int32_t)(100 * chance[1]) : 0);
}

void kb_light_set(const float *next) {
    for (uint8_t i = 0; i < 26; i++) letters[i] = kb_likelihood(next[KB_FIRST_LETTER + i]);
    trace();
}

void kb_light_clear(void) {
    memset(letters, 0, sizeof letters);
}
