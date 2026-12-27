/* What main.c needs of display.c. On a monitor the firmware is in main.c's place. */
#pragma once
#include "chip.h"

extern u32 example_ms;        /* the time */
extern u32 example_answer[2]; /* what the last request answered */
int example_picture(u8 *rgb); /* the panel's px, three bytes each; 0: nothing is shown */
