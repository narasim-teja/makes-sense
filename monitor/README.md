# The monitor

Four small worlds live inside an HP M27f monitor, on the monitor's own chip. A
learned model runs them: it reads the weather, the ground, the plants and the
animals, and decides what each does next, about four times a second. The
monitor draws them itself, with the hardware meant for its menu. A computer
starts a world over the display cable, and from then on the monitor runs it alone.

Rain falls, plants sprout and die back, animals graze, hunt, breed and flee,
and the days and seasons turn. The monitor's four buttons press on the world:
rain, sun, seeds, and a call the animals hear.

[The page](web/) runs the same C and the same model in a browser, and opens the
monitor down to its weights. To see it, with [bun](https://bun.sh):

```
cd web && bun install && bun run dev
```

![The monitor pulled apart: the glass, the layers the picture is drawn in, the chip, then the model as four boards with a pixel for every weight](images/open.webp)

## How it works

1. **A rule makes worlds.** `tiles/` holds an ecosystem written by hand: four
   climates, plants that spread, animals that eat and are eaten. It is the
   teacher.
2. **A model learns the rule.** One network of 104,611 numbers learns to take
   every land a step further. It is told the climate and each animal's traits,
   never which land it is in.
3. **The model becomes integers.** Its weights are rounded to 8 and 16 bits, and
   the state and the sums are 32-bit. The integer model in Python is the
   reference, and the C matches it bit for bit.
4. **The chip draws it.** The world is painted as 480 x 270 pixels in cells of
   12 x 18, four colours to a cell, through the menu overlay's own memory.
5. **It goes in the free flash.** The monitor's firmware stays as it is but for
   a few calls, which now pass through our code on their way.

The chip is a MediaTek/MStar MT9700 scaler with an AEON R2 CPU at 345 MHz. The
model and the world it keeps take 22 KB of its RAM. The whole program takes 30 KB,
plus about 1 KB of the firmware's own stack while it runs. One frame of the picture
would take 130 KB at a byte a pixel, which is why it is drawn in tiles.

When we started we found no public compiler for the CPU, so we built our own tools in
[`cpu/aeon/`](cpu/aeon/): a disassembler, an assembler and an emulator from one table of the
instruction set, and C compiled with GCC's OpenRISC backend and translated for the
AEON. Read with it, all 20,117 jumps in the firmware's main code land on the start
of an instruction. There is now also
[mstar-monitor-firmware](https://github.com/JonathanNakandala/mstar-monitor-firmware),
a separate project for other MStar monitors with an LLVM compiler for this CPU.

![The four worlds on the HP M27f itself: the snowfield under an aurora, the mountains in rain, the island and the desert by day](images/worlds.webp)

## What was measured

On one HP M27f, 27 December 2026:

| | |
|---|---|
| World steps | about 4 a second |
| Frames, a quiet world | 18.7 to 22.3 a second |
| Frames, in rain | 15.0 to 17.0 a second |
| Cells that looked wrong, by camera | 0 to 6 of 600 in each photo, put down to glare and an overexposed moon |

These are from the build the monitor runs. The code here is the same worlds,
reorganised so that other displays can use it, and checked on an emulator to draw
the same picture. An image built from it is a new one: it has been run on the
emulator, not flashed.

The monitor's own buttons work, and a world carries on with the HDMI cable out.

## Before you try it on a monitor

**Writing a monitor's flash can brick it.** Nothing here writes one unless you
run the write command by hand. If you do, you do it at your own risk, on an
HP M27f only. **Back up your monitor's own firmware first**: read it twice, check
that the two copies match, and keep one somewhere safe.
[displays/hp_m27f/](displays/hp_m27f/) has the steps, what is checked on the
way, and how to go back.

The firmware belongs to HP. It is not in this repository, and an image you
build contains it, so do not share one.

## Layout

```
web/                 the page: the monitor's C and model in the browser, drawn with three.js
tiles/               the worlds: the rule, the model that learns it, its integers, the picture, and the C all displays share
displays/example/    the smallest display, for your computer: copy it to port the worlds
displays/hp_m27f/    the HP M27f: what it does for the shared C, its patch, and what we know of its firmware
scalers/mt9700/      the scaler chip: its registers, its overlay, and the C that draws in it
cpu/aeon/            the AEON R2: disassembler, assembler, emulator, and C for it
probes/              macOS tools that talk to a monitor over the display cable
```

`tiles` knows no display: `tiles/c/display.h` is all it asks of one. `cpu/aeon`
knows no monitor, and `scalers/mt9700` is the chip whatever monitor it is in.
What belongs to one monitor's firmware is in `displays/`.

Each Python package uses [uv](https://docs.astral.sh/uv/). In any of them:

```
uv run ruff format . && uv run ruff check . && uv run pytest
```

Compiling for the chip needs Docker. Tests that need Docker or the firmware
skip without them.

## Another monitor

[PORTING.md](PORTING.md) has the steps. The first half needs no monitor: the
worlds run on your computer through the same functions a monitor has to supply,
and [displays/example/](displays/example/) is a small display to copy.
