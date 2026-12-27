# The monitor's page

One screen that shows the small living worlds that run inside a monitor, and what runs them. The world on it is not a
film: the monitor's own C steps the monitor's own model, here in the browser. It can be made to rain, turned until the
picture shows its depth, and opened: the picture comes apart into the layers it is drawn in, with a chip behind them and
then the model, a pixel for every weight.

A browser cannot reach a real monitor's display cable, so this is a copy of what the monitor runs, and it is held to it:
`bun test` takes every land 180 steps, under every button in turn, and compares the state with the integer model's in Python, bit for
bit; and it lays the page's layers over one another and compares them with the picture the monitor's program makes.

Two things are not the monitor's. The case, the board and the chip are drawn as plain stand-ins. And the page shows the
picture's colours as they are, where the monitor has to show them through cells of four colours each.

## Run it

```
bun install
bun run dev          # the page, at the address it prints
bun run check        # format, lint and types
bun test             # the world against the integer model in Python, the layers, the boards, the poses, the links, the stage, the wheel
bun run build        # a static page in dist/
```

A place has an address: `#island`, `#snowfield+open`, `#desert+weather` (a land, then `open` or one of the model's
boards: `weather`, `plants`, `animals`, `fates`), and changing it on an open page goes there. A browser with no WebGL, or
one that loses it, gets the picture alone, on a flat screen. With `?hero` the page is the first screen of a writeup, in a
frame there (`src/hero.ts`).

## Rebuild what it serves

These are kept in the repository, so the steps above need only `bun`. Rebuild them when the monitor's C, its model or
its tables change.

| File | Made by | From |
|---|---|---|
| `public/model.bin`, `src/generated/*.json`, `wasm/chip.h` (not kept) | `uv run python -m tiles.chip.page` in `../tiles/` | the kept model, stepped by the integer model in Python; or a trained run's folder, if you name one, which also replaces the model |
| `public/world.wasm` | `bun run wasm`, with the compiler `keyboard/makes_sense/web/setup.sh` fetches (it needs `zsh`) | `../tiles/c/` and `wasm/*.c` |

## Layout

```
wasm/web.c          the worlds behind a few functions a page can call; display.c is the page as a display of theirs
                    (../tiles/c/display.h); back.c and front.c paint one layer alone
src/world.ts        those functions from TypeScript
src/load.ts         fetches the program and the model, and ties the stage to the page's address
src/stage.ts        the world's life on the page: its clock and its pause, the press held on it, what a visitor can do
src/scene.ts        the monitor drawn with three.js; flat.ts the picture alone, where there is no WebGL
src/motion.ts       what moves it: a hand, the arrow keys, the wheel, the page's buttons
src/pose.ts         where its parts stand and how the eye fits them in the page: numbers only
src/materials.ts    how a layer and a board of weights are drawn
src/case.ts         the case, the back, the board with the chip
src/boards.ts       the model laid out as four boards, one for each thing it decides
src/link.ts         the page's addresses
src/hero.ts         the page in a writeup's frame: the wheel left to the writeup, whose scrolling opens the monitor
src/App.tsx         the page; src/components/ its parts
```

React holds the page's words and buttons. The world and the scene run beside it, not through it: they change thirty
times a second. The look is the keyboard's page's (`../../keyboard/makes_sense/web`), kept as Tailwind's theme in `src/style.css`.
