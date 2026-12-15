#pragma once

// Each key the keyboard types itself is held for a moment, so no computer or app drops or merges one.
#define TAP_CODE_DELAY 2

// Keychron's QMK picks the settings pages with a loop that, on a chip reporting 128 KB, lands at page 44
// (0x08016000) and erases ~40 KB of firmware on the first boot. Pin them to the last three pages instead:
// 0x0801E800-0x0801FFFF, which the 124,928-byte flash budget keeps free.
#define WEAR_LEVELING_EFL_FIRST_SECTOR 61
