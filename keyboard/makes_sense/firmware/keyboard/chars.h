// The characters the keyboard reads and writes, and the model's symbols for them (symbols.h).
#pragma once
#include <stdbool.h>
#include <stdint.h>

bool kb_is_capital(char c);
char kb_lower(char c);

// A letter or an apostrophe: what a word on the list is made of.
bool kb_in_word(char c);

// The symbol the model reads for `c`.
uint8_t kb_symbol_of(char c);

// The character a suggestion writes for `symbol`: a letter, a space, an apostrophe or a mark the student writes;
// 0 for a symbol that ends the suggestion (end of text, a control, <unk>, a digit).
char kb_char_of(uint8_t symbol);
