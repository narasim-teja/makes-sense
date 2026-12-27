# HP M27f

The HP M27f (27", 1920x1080) has a MediaTek/MStar MT9700 scaler with an AEON R2
CPU. This package is the program that runs four small worlds inside it, the
patch that puts the program beside the firmware, and what we know of the
firmware itself: where its code runs, how it reaches the registers, how it
draws the on-screen display, and what it leaves free.

**Writing a monitor's flash can brick it.** Only one HP M27f, with one version
of its firmware, has been written with this. Read [Flash it](#flash-it) before
you do it: what happens then is at your own risk.

## What runs

The firmware stays as it was but for twelve calls. Two are in its main loop: on
every pass they go through a 4 KB stub of ours, which counts the pass, calls our
program, serves one request from the computer, and goes on to the function the
firmware meant to call. Five are its reads of the buttons, and five its writes to
the OSD's font memory, which our program has to hear of.

The program sits in the free flash past the firmware. A step at a time it runs
the model, 104,611 numbers in 8-bit and 16-bit integers, on the world in the
CPU's spare RAM. Between steps it draws: 480 x 270 art pixels in 600 cells of
the OSD's window 5, which the firmware never uses. A cell is drawn again only
when what it shows has changed. Each turn it takes about 20 ms at most, unless
one stage of the model needs longer, and then gives the CPU back.

Nothing starts by itself. A monitor that holds the worlds is as it was until the
computer asks for one, and again after its power has been cut. Turning it off by
its button does not cut the power: a world that was running comes back.

The rules are in Python and the C follows them. `../../tiles` holds the model, the
picture, the schedule and the buttons, in both. This package holds what is this
monitor's own: `far/display.c` does what `../../tiles/c/display.h` asks. The
tests run the C and compare every word and every pixel.

## Modules

| Module | Job |
|---|---|
| `hp_m27f/image.py` | Flash bytes to addresses (address = file offset − 0x6000), the code region, little-endian data. |
| `hp_m27f/boot.py` | The bootloader (flash 0-0x6000): it maps the image at 0x6000 and starts it without checking it. |
| `hp_m27f/access.py` | The firmware's register accessors, and every register access with a constant register number. |
| `hp_m27f/osd.py` | Its OSD routines, the font source format in flash, the text font, the palettes. |
| `hp_m27f/usage.py` | What it uses of the OSD, computed from the code: windows, font loads, text slots, and so what is free. |
| `hp_m27f/firmware.py` | The firmware's calls the patch changes, and the words it reads. |
| `hp_m27f/stub.py` | The stub in assembly. |
| `hp_m27f/research.py` | Commands of the stub the worlds do not use. |
| `hp_m27f/patch.py` | The patch: what it changes, and the checks before a file is written. |
| `hp_m27f/far.py`, `far/` | The program: our C, built for the AEON and placed past the firmware. `far.py` writes its constants (`chip.h`) from the Python that defines them. |
| `hp_m27f/ram.py` | The RAM the program may use, by region. |
| `hp_m27f/display.py`, `far/display.c` | This monitor for the shared program (`../../tiles/c/display.h`): window 5, the model's place in flash, the RAM. |
| `hp_m27f/buttons.py` | Its keys, and the flag that keeps its panel lit. |
| `hp_m27f/mailbox.py`, `hp_m27f/drive.py`, `hp_m27f/serdb.py` | The computer's side: the steps of each request, and the answers decoded. |

What is not about HP's firmware is beside this package: `../../cpu/aeon` (the
CPU) and `../../scalers/mt9700` (the scaler's registers and OSD engine).

## Your firmware

The firmware is HP's, so it is not in this repository. Read your own monitor's
1 MB flash, as [the probes' README](../../probes/README.md) says, and put it here
as `firmware.bin` (or name it: `python -m hp_m27f --dump FILE ...`). Then:

```
uv run python -m hp_m27f free                     # windows and font slots the firmware leaves unused
uv run python -m hp_m27f osd                      # OSD routines and the registers they touch
uv run python -m hp_m27f text "HP M27f"           # the firmware's own font, as ASCII art
uv run python -m hp_m27f cells 0x7C648 8 --bpp 1  # glyph cells as load_font streams them
uv run python -m hp_m27f disasm 0x3544C 40        # disassemble at an address
```

## Build it

```
uv run python -m hp_m27f patch worlds.bin
```

This needs Docker, for the compiler. It writes a new file: your dump with the
changed calls, the stub, the program, and the model the web page serves
(`../../web/public/model.bin`). `--model` takes another blob or a trained run's
folder (`tiles.ecolearn`). It never writes over a file, and it touches no monitor.

It stops, and writes nothing, unless:

- the dump is a whole 1 MB flash;
- each of the twelve calls is where we know it, byte for byte;
- the sector for the stub is blank, and lies between the exception vectors and
  the main code;
- the whole of the firmware's image is the one version we know, by its SHA-256;
- the sectors for the program and the model are erased, and past the image;
- the model has its magic word, length and CRC-32, and this program's layout.

It prints every change, and the length and CRC-32 to expect from the monitor.
The boot code, below 0x6000, is never changed. An image you build contains HP's
firmware, so do not share it.

## Check it

```
uv run ruff format . && uv run ruff check . && uv run pytest
```

Tests that need the dump, Docker or a C compiler skip without them. With all
three they run the patched image on an emulator of the CPU: the stub on every
kind of request, the firmware's own font and button code through our routines,
the model against the integer model in Python, and frames of every world against
the picture drawn in Python, cell by cell. `MODEL_RUN`, set to the folder of the trained run the
model came from, adds the check in `../../tiles` that the model is made from it.

An emulator is not the chip: it takes the AEON's instructions to do what we
believe they do.

## Flash it

At your own risk, on an HP M27f that is yours. If your firmware is another
version, `patch` refuses it: do not work around that.

1. Read [Before you write a monitor's flash](../../probes/README.md#before-you-write-a-monitors-flash).
   Dump the flash twice, compare the two, and keep a copy somewhere safe.
2. Build `worlds.bin` from that dump and run the tests with the dump in place.
   Build the tool too: `../../probes/build.sh`.
3. If a world is running, stop it (`worlds stop`, below).
4. Write it, with `6000` as the floor under which nothing is written:

   ```
   ../../probes/bin/mstar-isp write "HP M27f FHD" worlds.bin firmware.bin 6000
   ```

   It writes only the 4 KB sectors where the two files differ, and reads each
   one back.

To undo it, swap the files:

```
../../probes/bin/mstar-isp write "HP M27f FHD" firmware.bin worlds.bin 6000
```

This works while the computer still sees the monitor. If it does not, the way
back is a flash clip and a programmer on the chip itself.

## Start a world

`worlds` prints register steps and `serdb run` carries them out, over the display
cable. They write registers and RAM, never flash.

```
uv run python -m hp_m27f worlds about > steps.txt        # what program does the monitor hold?
../../probes/bin/serdb run "HP M27f FHD" steps.txt > out.txt
uv run python -m hp_m27f worlds answer < out.txt         # the length and CRC-32 `patch` printed

uv run python -m hp_m27f worlds start island > steps.txt # mountain, desert, island, snowfield
../../probes/bin/serdb run "HP M27f FHD" steps.txt
```

| Command | What it does |
|---|---|
| `worlds start [LAND]` | A world, shown and running. |
| `worlds stop` | The monitor as it was. |
| `worlds new SEED` | A new world, in the next land in turn. |
| `worlds year MINUTES` | How long a year lasts: 40 minutes unless told otherwise. |
| `worlds run on\|off`, `worlds show on\|off` | Hold the world still; give the display back. |
| `worlds mode on\|off` | World mode, below. |
| `worlds read NAME...` | Counts the program keeps, such as `STEPS` and `FRAMES`. |

In **world mode** the monitor's buttons are the world's. From the left they bring
rain, sun, seeds, and a call the animals hear; hold the third for two seconds for
a new world. The panel also stays lit for two hours with no source. Hold the
first button for two seconds to leave world mode, and the second and third
together to enter it. While a world runs, the firmware's menu still opens over it
outside world mode, and the picture comes back after.

## What was measured

On one HP M27f, written on 27 December 2026:

| | |
|---|---|
| World steps | about 4 a second |
| Frames, a quiet world | 18.7 to 22.3 a second |
| Frames, in rain | 15.0 to 17.0 a second |
| Frames, a clear night | 22.0 to 23.4 a second |
| Frames, a wet night | 14.3 to 16.0 a second |
| Wrong cells, by camera | 0 to 6 of 600 in every photo, put down to glare and the overexposed moon |

These are from the build the monitor runs. The code here is the same worlds,
reorganised so that other displays can use it, and checked on an emulator to draw
the same picture. An image built from it is a new one: it has been run on the
emulator, not flashed.

The monitor's own buttons and world mode work, and a world carries on with the HDMI
cable out.

## Another display

See [PORTING.md](../../PORTING.md).
