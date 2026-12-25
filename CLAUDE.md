# Working in this repository

Small models that run inside ordinary devices. One folder per project; so far
`keyboard/`. This file is for anyone changing the code, person or agent.
`AGENTS.md` is a link to it.

## The rule for every change

Fix causes, not symptoms. If something does not fit, change the design that
allowed it, even when that means new files, a new abstraction, or redoing a
part that works.

Not accepted:

- a special case for one input
- a flag bolted on to switch a behaviour
- the same logic written twice
- an error caught and dropped
- a test edited so that it passes

When a test fails, the code is wrong or the test's claim is wrong. Decide
which, and say so.

## How the keyboard project is built

- **Python is the reference, C follows it.** `student/predict.py` holds the
  decision rules; `firmware/keyboard/` is the same rules in C.
  `firmware/parity.py` and the tests compare the two. Change the rule in Python
  first, then make the C agree.
- **Generated files are generated.** `firmware/keyboard/symbols.h` and
  `rules.h` are written by `student/tables.py`. Do not edit them by hand.
- **A board is a folder** in `firmware/boards/`. Nothing board-specific goes in
  `firmware/engine/` or `firmware/keyboard/`.
- **The folder decides what is built.** Every C file in `firmware/engine/`,
  `keyboard/` and `qmk/` goes into the firmware. C that only runs on a computer
  goes in `firmware/desk/`.
- **The page runs the firmware's own C** as WebAssembly. No rule is written
  again in TypeScript.
- **Halo is a tool, not a dependency.** Training configs run in its image;
  nothing here imports it.
- **One module, one job.** A file's first lines say what it is for.

## Measuring

- Every number in a README or a comment was measured. When you add one, say
  what it was measured on. An estimate is labelled as one.
- The files in `eval_sets/` are frozen. Never train or tune on them.
- A timing from the Mac is not a timing from the chip. The chip's numbers come
  from the keyboard itself (Fn + Y).

## Commands

In `keyboard/` (Python through `uv`, never `pip`):

```
uv run ruff format . && uv run ruff check . && uv run pytest
```

In `keyboard/makes_sense/web/` (JavaScript through `bun`, never `npm`), once the
page is set up ("Run the page" in `keyboard/README.md`):

```
bun run wasm && bun test && bun run build
```

`bun run wasm` builds the C the page and its tests run. Without it they run the
last build, whatever the C says now.

All of these pass before a change is done.

## Commits

Conventional commits with the project as the scope, for example
`feat(keyboard): add a board for the Q1`. One change per commit; the subject
says what changed, the body why.

## Do not

- **Flash a keyboard** unless its owner asked for it in that conversation. A
  build is safe; a flash replaces what someone types on.
- **Commit** unless asked.
- Commit training text, trained models, QMK, the compiler or built firmware.
