// The keyboard's word list, read in place from the packed bytes makes_sense/student/packed_words.py writes.
// Nothing is unpacked but the small code tables.
#pragma once
#include <stdbool.h>
#include <stdint.h>

// Point the reader at a packed list. False if the bytes are not one this build can read.
bool kb_words_open(const uint8_t *packed);

// Whether `word` (lower-case letters and apostrophes, `length` of them) is listed.
bool kb_words_has(const char *word, uint8_t length);

// Alphabetical order, as memcmp gives it, for words that are not terminated: below, at or above 0. The candidates of
// a slip are kept in it, so words that share a beginning sit next to each other.
int kb_words_compare(const char *a, uint8_t a_length, const char *b, uint8_t b_length);

// Go through every listed word that starts with `letter`, a few per call so a key is never held up: start, then call
// kb_words_scan until it returns true, when all were visited. Words starting with other letters may be visited too.
// Each stem comes before the words its endings make. `word` is not terminated and is overwritten after `visit`
// returns. One scan at a time: starting another ends the one before.
typedef void (*kb_word_visit_t)(const char *word, uint8_t length);
void kb_words_scan_start(char letter);
bool kb_words_scan(kb_word_visit_t visit);
