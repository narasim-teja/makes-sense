#include "ms_qmk.h"

#include <string.h>

#include "keyboard.h"
#include "model.h"
#ifdef KB_TRACE
#    include "print.h"
#endif

// Written by makes_sense/firmware/build.py: the packed student, word list and guard, read in place from flash.
extern const uint8_t ms_model_data[], ms_words_data[];
#ifndef KB_NO_GUARD
extern const uint8_t ms_guard_data[];
#endif

// A key the computer starts repeating after it has been down this long (macOS waits about 375 ms) puts text on
// screen the keyboard never sees, so the line is forgotten.
#define HELD_MS 300
#define TOGGLE_FLASH_MS 600  // how long the letters and Space show the mode Fn + Space chose

static bool ready;
#ifdef RGB_MATRIX_ENABLE  // a board without RGB still gets fixes, suggestions and the guard
static uint8_t letter_led[26], tab_led = NO_LED, enter_led = NO_LED, space_led = NO_LED;
#endif
static uint16_t last_key;
static uint32_t last_press, toggled_at;
static bool last_down, toggled;

#ifdef KB_TRACE  // a debug build (build.py)
// The keyboard's decisions on QMK's debug console (`qmk console` on the computer).
void kb_trace(const char *event, const char *detail, int32_t a, int32_t b) {
    uprintf("ms %-12s \"%s\" %ld %ld\n", event, detail, (long)a, (long)b);  // quoted: a suggestion may end in a space
}
#endif

// Keys that change no text and move no cursor: the volume knob and the media, brightness and backlight keys.
static bool beside_the_text(uint16_t keycode) {
    switch (keycode) {
        case KC_MUTE:
        case KC_VOLU:
        case KC_VOLD:
        case KC_MNXT:
        case KC_MPRV:
        case KC_MSTP:
        case KC_MPLY:
        case KC_BRIU:
        case KC_BRID:
            return true;
    }
    return IS_QK_LIGHTING(keycode);
}

static char typed_char(uint16_t keycode, bool shift) {
    switch (keycode) {
        case KC_A ... KC_Z: return (shift ? 'A' : 'a') + (keycode - KC_A);
        case KC_1 ... KC_0: return (shift ? "!@#$%^&*()" : "1234567890")[keycode - KC_1];
        case KC_SPC: return ' ';
        case KC_MINS: return shift ? '_' : '-';
        case KC_EQL: return shift ? '+' : '=';
        case KC_LBRC: return shift ? '{' : '[';
        case KC_RBRC: return shift ? '}' : ']';
        case KC_BSLS: return shift ? '|' : '\\';
        case KC_SCLN: return shift ? ':' : ';';
        case KC_QUOT: return shift ? '"' : '\'';
        case KC_GRV: return shift ? '~' : '`';
        case KC_COMM: return shift ? '<' : ',';
        case KC_DOT: return shift ? '>' : '.';
        case KC_SLSH: return shift ? '?' : '/';
    }
    return 0;
}

// Type what the keyboard asks, with the user's modifiers out of the way.
static void drain(void) {
    kb_out_t out;
    while (kb_output(&out)) {
        uint8_t mods = get_mods();
        clear_mods();
        send_keyboard_report();
        switch (out.kind) {
            case KB_OUT_TEXT:
                send_string(out.text);
                break;
            case KB_OUT_SELECT_BACK:
                register_code(KC_LSFT);
                for (uint8_t i = 0; i < out.count; i++) tap_code(KC_LEFT);
                unregister_code(KC_LSFT);
                break;
            case KB_OUT_RIGHT:
                tap_code(KC_RGHT);
                break;
            case KB_OUT_BACKSPACE:
                for (uint8_t i = 0; i < out.count; i++) tap_code(KC_BSPC);
                break;
        }
        set_mods(mods);
        send_keyboard_report();
    }
}

#ifdef MS_PROFILE  // a board on a Cortex-M3, M4 or M7, which has the DWT cycle counter
extern uint32_t ms_profile[8];
uint32_t ms_cycles(void) {
    return DWT->CYCCNT;
}
#endif

void ms_qmk_init(void) {
#ifdef MS_PROFILE
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;  // the cycle counter, for Fn + Y's breakdown
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
#endif
#ifdef KB_NO_GUARD
    ready = kb_open(ms_model_data, ms_words_data, NULL);
#else
    ready = kb_open(ms_model_data, ms_words_data, ms_guard_data);
#endif
#ifdef RGB_MATRIX_ENABLE
    memset(letter_led, NO_LED, sizeof letter_led);
    for (uint8_t row = 0; row < MATRIX_ROWS; row++) {
        for (uint8_t col = 0; col < MATRIX_COLS; col++) {
            uint8_t led = g_led_config.matrix_co[row][col];
            if (led == NO_LED) continue;
            uint16_t keycode = keymap_key_to_keycode(0, (keypos_t){.row = row, .col = col});
            if (keycode >= KC_A && keycode <= KC_Z) letter_led[keycode - KC_A] = led;
            if (keycode == KC_TAB) tab_led = led;
            if (keycode == KC_ENT) enter_led = led;
            if (keycode == KC_SPC) space_led = led;
        }
    }
#endif
}

// Type out how long 64 model steps take on this chip.
static void type_stats(void) {
    float next[MS_SYMBOLS];
    kb_key_other(timer_read32());  // the text on screen is about to change
    drain();                       // a suggestion it removes goes before the report, not after
    ms_truncate(0);
#ifdef MS_PROFILE
    memset(ms_profile, 0, sizeof ms_profile);
#endif
    uint32_t start = timer_read32();
    for (uint8_t i = 0; i < 64; i++) ms_step(17 + i % 26, next);
    uint32_t took = timer_elapsed32(start);
    ms_truncate(0);
    send_string("makes-sense: 64 model steps in ");
    send_string(get_u16_str((uint16_t)took, '0'));
    send_string(" ms\n");
#ifdef MS_PROFILE
    // Where the time went, in tenths of a ms over the 64 steps. No spaces: some editors turn two into a period.
    static const char *const parts[8] = {"norm=", ",qkvo=", ",rope=", ",keep=", ",attn=", ",mlp=", ",silu=", ",out="};
    for (uint8_t i = 0; i < 8; i++) {
        send_string(parts[i]);
        send_string(get_u16_str((uint16_t)(ms_profile[i] / (STM32_SYSCLK / 10000)), '0'));
    }
    send_string("\n");
#endif
    kb_new_line();
}

static bool repeated(void) {
    return (typed_char(last_key, false) || last_key == KC_BSPC) && timer_elapsed32(last_press) > HELD_MS;
}

bool ms_qmk_key(uint16_t keycode, keyrecord_t *record) {
    bool ours = keycode == MS_TOGG || keycode == MS_STAT;
    uint32_t now = timer_read32();
    if (!record->event.pressed) {
        if (keycode == last_key && last_down) {
            last_down = false;
            if (ready && repeated()) kb_key_other(now);
        }
        return !ours;
    }
    if (ready && last_down && repeated()) kb_key_other(now);
    last_key = keycode, last_press = now, last_down = true;
    if (keycode == MS_TOGG) {
        if (ready) {
            kb_mode_t mode = kb_mode();
            kb_set_mode(mode == KB_GHOST_TEXT ? KB_TAB_ONLY : mode == KB_TAB_ONLY ? KB_OFF : KB_GHOST_TEXT);
            drain();  // a suggestion shown in the mode before is removed
        }
        toggled = true, toggled_at = now;
        return false;
    }
    if (keycode == MS_STAT) {
        if (ready) type_stats();
        return false;
    }
    if (!ready || !kb_enabled()) return true;
    if (keycode == KC_LSFT || keycode == KC_RSFT || IS_QK_MOMENTARY(keycode)) return true;  // part of typing
    if (beside_the_text(keycode)) return true;
    kb_verdict_t verdict;
    uint8_t mods = get_mods();
    if (keycode == KC_ENT) {
        verdict = mods & ~MOD_MASK_SHIFT ? kb_key_enter_modified(now) : kb_key_enter(now);
    } else if ((mods & ~MOD_MASK_SHIFT) || host_keyboard_led_state().caps_lock) {
        verdict = kb_key_other(now);  // a shortcut, or text the keyboard cannot follow
    } else if (keycode == KC_BSPC) {
        verdict = kb_key_backspace(now);
    } else if (keycode == KC_TAB) {  // Shift+Tab is the computer's (moving back through fields), never an accept
        verdict = mods & MOD_MASK_SHIFT ? kb_key_other(now) : kb_key_tab(now);
    } else {
        char c = typed_char(keycode, mods & MOD_MASK_SHIFT);
        verdict = c ? kb_key_char(c, now) : kb_key_other(now);
    }
    drain();  // before the key itself: Enter must not land before the suggestion it removes
    return verdict == KB_PASS;
}

void ms_qmk_work(void) {
    if (!ready || !kb_enabled()) return;
    kb_work(timer_read32());
    drain();
}

#ifdef RGB_MATRIX_ENABLE
static void set_led(uint8_t led, uint8_t led_min, uint8_t led_max, uint8_t r, uint8_t g, uint8_t b) {
    if (led != NO_LED && led >= led_min && led < led_max) rgb_matrix_set_color(led, r, g, b);
}

void ms_qmk_light(uint8_t led_min, uint8_t led_max) {
    if (toggled && timer_elapsed32(toggled_at) < TOGGLE_FLASH_MS) {  // ghost text green, Tab-only blue, off red
        kb_mode_t mode = ready ? kb_mode() : KB_OFF;
        uint8_t r = mode == KB_OFF ? 255 : 0, g = mode == KB_GHOST_TEXT ? 255 : 0, b = mode == KB_TAB_ONLY ? 255 : 0;
        for (uint8_t i = 0; i < 26; i++) set_led(letter_led[i], led_min, led_max, r, g, b);
        set_led(space_led, led_min, led_max, r, g, b);
        return;
    }
    toggled = false;
    if (!ready || !kb_enabled()) return;
    // The likeliest letters, brightest first, with every other letter dark so they stand out.
    uint8_t top[3];
    float chance[3];
    uint8_t n = kb_light_top(top, chance);
    if (n) {
        for (uint8_t i = 0; i < 26; i++) set_led(letter_led[i], led_min, led_max, 0, 0, 0);
        for (uint8_t r = 0; r < n; r++) {
            uint8_t v = kb_light_level(chance[r]);
            set_led(letter_led[top[r]], led_min, led_max, v, v, v);
        }
    }
    if (kb_offering() && tab_led >= led_min && tab_led < led_max) rgb_matrix_set_color(tab_led, 0, 200, 255);
    if (kb_holding() && enter_led >= led_min && enter_led < led_max) rgb_matrix_set_color(enter_led, 255, 0, 0);
}
#endif
