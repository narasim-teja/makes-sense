# Bring the worlds to another display

The worlds, their model and their picture are the same C on every display. A port
is a folder that says how one display does a few things: tell the time, put a
small tile on the screen, read four buttons. The contract is one short file,
[`tiles/c/display.h`](tiles/c/display.h).

There are three to look at:

| Display | What it shows |
|---|---|
| [`displays/example/`](displays/example/) | The smallest one. It runs on your computer and writes a picture. Copy this one. |
| [`displays/hp_m27f/`](displays/hp_m27f/) | A real monitor, with its maker's firmware around the worlds |
| [`web/wasm/`](web/wasm/) | A web page, which paints the picture's layers itself |

The worlds have run on one real monitor. Everything below about a second one is
what we would do, not what we have done.

## What the display needs

| | |
|---|---|
| Free RAM | about 22 KB for the world and a step, about 8 KB for the program's own variables: 30 KB. On top of that, 1 KB of the caller's stack |
| Free flash | 147,492 bytes for the model, and the program: 123 KB on the HP M27f's CPU |
| Tiles | 40 x 15 cells of 12 x 18 pixels, four colours to a cell, 256 palette entries, room for 604 glyphs |
| Time | a count of milliseconds, and a finer one if there is one |
| CPU | the HP M27f's runs at 345 MHz and makes about 4 steps a second, sharing it with the firmware |

Fewer glyphs still work, but some cells are then drawn late. A display
with another kind of tile needs another picture: `tiles/c/picture.h` is what the
program asks of one.

## First on your computer

You can do all of this without a monitor.

1. Read `tiles/c/display.h`, then `tiles/c/program.h`.
2. Run [the example](displays/example/), and check that it draws a world.
3. Copy `displays/example/` to `displays/<maker>_<model>/`.
4. In Python, describe your display (`tiles.chip.header.Display`): where its free
   RAM is, how fast its clock counts, which glyph codes you may use.
   `tiles.chip.plan.needs()` says how many bytes each stretch of RAM must have.
5. Write each function of `display.h` for it. Leave the ones you cannot do yet as
   the example has them. The worlds run without buttons, and without knowing
   whether a source is there.

`chip.h` is written for you from the Python. Do not edit it.

## Then in a monitor

**Writing a monitor's flash can brick it.** Do not start on a monitor you cannot
afford to lose, and do not write one until you have a way back.

1. **Look.** Build the tools (`probes/build.sh`, on an Apple Silicon Mac) and run
   `probes/bin/i2cscan`. An MStar scaler answers on 0x49.
2. **Read its flash, twice.** `MSTAR_DISPLAY="its name" probes/bin/mstar-isp dump first.bin`.
   Reading writes nothing, but the picture stops until the scaler resets. Compare
   the two files, and keep one somewhere safe. It is your way back while the
   computer still sees the monitor. When it does not, only a flash clip and a
   programmer on the chip will do, so have those first.
3. **Find your way in the firmware.** You need where the image loads and where its
   code is, its main loop, a millisecond counter, RAM nothing uses, and flash
   nothing uses. `displays/hp_m27f/hp_m27f/image.py` and its tests show how we
   checked the first two. `cpu/aeon/` disassembles, assembles and emulates an
   AEON R2. For another CPU you need your own tools and a C compiler.
4. **Find a tile layer the firmware leaves alone.** On an MT9700 the drawing is done
   already, in `scalers/mt9700/`. Another chip gets its own folder beside it.
5. **Get called.** Something in the main loop has to call `program_tick()`, as often
   as it can and never from an interrupt. On the HP M27f a tick holds the loop for
   about 20 ms, and the monitor does not mind.
6. **Get asked.** A computer has to be able to pass one number in and read two back.
   We use a few registers nothing else touches.
7. **Start with nothing running.** The worlds must begin only when asked. Then a
   mistake in them is cured by cutting the power. RAM can outlast a new image, so
   call `program_forget()` before anything else whenever the image has changed.
8. **Refuse what you do not know.** The build for the HP M27f stops if one byte of
   the firmware differs from the one we know. Make yours do the same.
9. **Test on an emulator before the monitor.** Then try the self-test, the model's
   hash, and the picture, in that order.

## Send it

Open an issue with the "Another monitor" form if you want company, or a pull
request when you have something. It does not have to be finished. Say what you
wrote to, on which model, and how you would have gone back. Never send a firmware
dump or an image built from one: they belong to the monitor's maker.
