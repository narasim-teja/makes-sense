# The keyboard

A 5-layer character-level transformer (35,856 parameters, 36 KB in 8-bit)
runs inside the firmware of a Keychron V1, beside a 15,000-word list. The chip
is an STM32L432: 80 MHz, 128 KB of flash, 64 KB of RAM.

[Writeup and live demo](https://huggingface.co/spaces/makes-sense/keyboard)

## What it does

- **Complete.** Pause, and it types the rest of the word as selected text.
  Tab keeps it; typing on replaces it.
- **Fix.** While you type a word that is not on the list, it weighs the listed
  words one edit away. If one of them wins, it retypes the word at the space.
- **Light.** The backlight shows the three letters most likely to come next.
- **Guard.** Enter is held once on a message that holds a secret or reads as
  abuse. A second Enter sends it.

| Key | Does |
|---|---|
| Fn + Space | Cycles ghost text, Tab-only (for terminals) and off |
| Fn + Y | Types out how long the model takes on this chip |

## What was measured

Scored on three frozen sets of items. Completion is keystrokes saved per
prompt; fixing is keystrokes saved per 100 words at one slip in 50.

| Job | Set | macOS built-in | This keyboard |
|---|---|---|---|
| Complete | chat | +0.039 | +0.246 |
| Complete | commit messages | -0.494 | +0.147 |
| Fix | chat | +1.9 | +7.2 |
| Fix | commit messages | -8.0 | +7.0 |
| Fix | real typos from commits | -5.5 | +4.0 |

This is the shipped model, trained once. It was the luckiest of five training
seeds on chat completion: the mean gain over macOS there is +0.189, against
+0.207 for this one.

On the keyboard itself, a model step takes 6.0 ms (64 steps in 387 ms). It took
11.2 ms before [Robert Ritz's](https://huggingface.co/makes-sense/keyboard-36kb/discussions/2)
changes, when a fix landed 80 to 130 ms after the space and a suggestion took
about 170 ms once typing had paused. Those two have not been timed again. The
keyboard now works a fix out while the word is being typed, so it is often ready
at the space. The firmware uses 121,028 of 126,976 usable bytes of flash.

The teacher is Gemma 4 E2B, trained with [Halo](https://github.com/whitecircle/halo)
for the same jobs. On chat completion it went from -1.154 to +0.430 keystrokes
per prompt. The keyboard's model is not distilled from it: adding the
teacher's text changed nothing at 36 KB. They share the benchmark.

The table comes from the Python version of the rules, which the C firmware
follows. On 2,000 held-out fixes and 2,000 held-out suggestions the two made the
same decision every time. They repaired 58.5% of the slips there and changed 3
of 1,018 correct words.

## What it gets wrong

- The guard is weak: balanced accuracy 0.74, against 0.90 for the teacher.
- It fixes one edit per word, and only toward listed words.
- It is English only and assumes a US QWERTY layout.
- It cannot see the mouse. A click while a suggestion is shown leaves the
  suggestion in the text.
- The RP2040 board has been built, never flashed or timed.

## Run it

Everything runs from this folder. You need `uv`, and a C compiler for the
tests. The page also needs `bun` and `zsh`.

```
uv sync
uv run ruff format . && uv run ruff check . && uv run pytest
```

### Download the packed model

The firmware and the page both carry the packed model, word list and guard from
[makes-sense/keyboard-36kb](https://huggingface.co/makes-sense/keyboard-36kb).
This puts them in `build/packed/`. `uv sync` has installed `hf`.

```
uv run hf download makes-sense/keyboard-36kb --include 'packed/*' --local-dir build
```

### Build the firmware

QMK's build needs its command line tool (`uv tool install qmk`) and `dfu-util`
(`brew install dfu-util` or `apt install dfu-util`).

```
uv run python -m makes_sense.firmware.build setup      # once: QMK and the ARM compiler
uv run python -m makes_sense.firmware.build build --board keychron_v1_ansi_encoder \
    --model build/packed/student.bin --words build/packed/words.txt --guard build/packed/guard.bin
```

A build never flashes. To flash a Keychron V1, back up its firmware first;
that is the only way back.

```
# unplug, hold Esc, plug in: the keyboard is now in update mode
dfu-util -a 0 -d 0483:df11 -s 0x08000000:131072 -U stock-backup.bin      # once
dfu-util -a 0 -d 0483:df11 -s 0x08000000:leave -D <the built .bin>
```

### Run the page

```
uv run python -m makes_sense.firmware.web_inputs --model build/packed/student.bin \
    --words build/packed/words.txt --guard build/packed/guard.bin --out makes_sense/web/public
cd makes_sense/web
./setup.sh             # once: the WebAssembly compiler and the packages
bun run wasm && bun run dev
```

### Train and score

Training runs in Halo's image on a rented GPU, through Modal
(`makes_sense/modal_app.py`) or Hugging Face Jobs (`makes_sense/hf_jobs.py`).
Each file's first lines give its commands. Halo is not a dependency of this
package. Inside that image, on one GPU:

```
python -m makes_sense.eval.run --model makes-sense/keyboard-gemma4-e2b --name teacher --out /tmp/eval
```

## Another keyboard

| Board | Chip | State |
|---|---|---|
| Keychron V1, ANSI with knob | STM32L432 | Runs. 6.0 ms a model step |
| Keychron K8 Pro, ANSI RGB | STM32L432 | Runs on Robert Ritz's, 5.7 ms a step by Robert's measurement. Its letter lights are off: with them, the model does not fit. `build.py` cannot build it yet: it needs Keychron's fork of QMK |
| 1upkeyboards pi60 RGB | RP2040 | Builds. Never flashed or timed |

A board is a folder in `makes_sense/firmware/boards/`: a `device.toml` with its
flash, RAM and timings, and a QMK `keymap/`.

`compile plan` builds the board once and says which size of model fits it. It
needs the packed files and the firmware `setup` above.

```
uv run python -m makes_sense.firmware.compile plan --board 1upkeyboards_pi60_rgb --by-memory \
    --s0 build/packed/student.bin --words build/packed/words.txt --guard build/packed/guard.bin
```

`--board` is the name of the board's folder. `--by-memory` is for a board
nobody has timed. Without it, such a board gets no size.

## Layout

```
makes_sense/
  firmware/    C: engine/ (the model), keyboard/ (the four jobs), qmk/ (the glue), boards/,
               desk/ (a text field for the tests and the page, not in the firmware)
               Python: build, fit check, and parity between the C and the Python
  student/     the keyboard's model: shape, training, decision rules, word list, guard
  data/        the training data, and the check that it shares no text with the eval sets
  rl/          the teacher's rewards and offline GRPO groups
  configs/     Halo configs and the White Circle policies
  eval/        the benchmark; eval_sets/ holds its frozen items
  web/         the page, running the firmware's C as WebAssembly
  tests/
```

## Data

| Source | Used for | Licence |
|---|---|---|
| WildChat-1M | training text, reply probes | ODC-BY |
| Civil Comments | training text, guard rows, abuse probes | CC0-1.0 |
| oasst2 | chat eval sets | Apache-2.0 |
| CommitPackFT | commit eval sets, real typos | each repository's own, permissive only |
| Gretel PII masking | secret guard rows, secret probes | Apache-2.0 |
| Nemotron-PII | guard eval set | CC-BY-4.0 |
| Measuring Hate Speech | guard eval set | CC-BY-4.0 |

The keys and card numbers in the guard sets and secret probes come from the two
PII datasets, which are synthetic.
