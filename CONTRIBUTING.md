# Contributing

Ports, fixes, speed-ups and bad corrections you ran into are all welcome. Open
an issue first if the change is large. Otherwise a pull request is fine, and it
does not have to be finished.

[CLAUDE.md](CLAUDE.md) has the rules the code follows. It is short, and it
applies to people as much as to agents. The two that come up most:

- The rules live in Python and the C copies them. Change the Python first
  (`student/predict.py` for the keyboard, `monitor/tiles/` for the monitor).
- The files in `eval_sets/` are frozen. Do not pick a threshold or train
  anything on them. `student/tune.py` tunes on held-out text.

## Before you open a pull request

In `keyboard/`:

```
uv sync
uv run ruff format . && uv run ruff check . && uv run pytest
```

If you touched the C or the page, set the page up first, as the
[keyboard README](keyboard/README.md#run-the-page) says. Then, in
`keyboard/makes_sense/web/`:

```
bun run wasm && bun test && bun run build
```

`bun run wasm` builds the C the page and its tests run. Without it they run the
last build, not your change.

For the monitor, run the checks of the package you changed; [CLAUDE.md](CLAUDE.md#commands)
lists them. Compiling for its chip needs Docker.

GitHub runs the same checks, and builds the Keychron V1 firmware to see that it
still fits. The V1 has 5,948 bytes of flash to spare, so say so if your change
adds code.

Keep one change to a pull request. A port and a speed-up are two.

## Adding a keyboard

1. Copy a folder in `keyboard/makes_sense/firmware/boards/` and fill in its
   `device.toml` and `keymap/`. Nothing about one board goes in `engine/` or
   `keyboard/`.
2. Build it. The build says whether it fits and never flashes.
3. Back up the keyboard's own firmware before you flash.
4. Press Fn + Y and put the timing in `device.toml`, with what you measured it
   on. If you have not flashed it, say that and leave the timing out.

## Adding a monitor

[monitor/PORTING.md](monitor/PORTING.md) has the steps, and half of them need no monitor.
Reading a monitor's firmware changes nothing on it. Writing it can brick it, so
say in the pull request what you wrote, on which model, and how you would have
gone back. Never send a firmware dump or an image built from one: they belong to
the monitor's maker.

## Numbers

Give a number only if you measured it, and say on what. A timing from a computer
does not count as one from the keyboard or the monitor.

## Licence

By sending a change you agree to release it under the licence of the files it
touches: [Apache-2.0](LICENSE) unless [NOTICE](NOTICE) says otherwise.
