# The smallest display

The worlds on this computer, with a picture file for a panel. It is here to be
copied: a display for another monitor is this folder with real registers in it.

```
uv run --project ../../tiles python example.py island island.png
```

This needs `cc`, a C compiler. It builds the shared C with the two files here,
starts the land from the model the web page serves, calls the program's tick on
a pretended clock, and writes what the panel would show.

| File | On a monitor |
|---|---|
| `display.c` | The same functions, on the monitor's own registers. Each says what a monitor does there. [`../../tiles/c/display.h`](../../tiles/c/display.h) is the contract. |
| `example.py` | The display's numbers (`DISPLAY`): its free RAM, its clock, its glyph codes, how long its firmware may be held up. |
| `main.c` | The firmware's main loop, which calls the tick, and the computer that sends requests. |
| `../../tiles/c/host/memory.h` | Your own `memory.h`: where the RAM and the model's blob are. |

[`../hp_m27f/`](../hp_m27f/) is a real one. It has more to do: find free flash and
RAM, get called from the firmware's loop, and build for the chip's CPU.

`tiles/tests/test_example.py` holds this display to the integer model in
Python: every bit of the world's state after 180 steps, and every pixel, in all
four lands.
