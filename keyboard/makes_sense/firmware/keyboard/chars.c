#include "chars.h"

#include "symbols.h"

bool kb_is_capital(char c) {
    return c >= 'A' && c <= 'Z';
}

char kb_lower(char c) {
    return kb_is_capital(c) ? (char)(c - 'A' + 'a') : c;
}

bool kb_in_word(char c) {
    return (c >= 'a' && c <= 'z') || kb_is_capital(c) || c == '\'';
}

uint8_t kb_symbol_of(char c) {
    return c >= 32 && c <= 126 ? KB_SYMBOL_OF[c - 32] : KB_UNK;
}

char kb_char_of(uint8_t symbol) {
    if (symbol >= KB_FIRST_LETTER && symbol < KB_FIRST_LETTER + 26) return (char)('a' + symbol - KB_FIRST_LETTER);
    static const char MARKS[] = " '.,?!-";
    for (uint8_t i = 0; MARKS[i]; i++) {
        if (symbol == kb_symbol_of(MARKS[i])) return MARKS[i];
    }
    return 0;
}
