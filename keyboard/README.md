# A small language model that lives in a keyboard

![The page that shows it: the keyboard opened up, its keys lifted, the model's five layers under them, and a fix being typed in vermilion](images/page.png)

This keyboard has a language model in its firmware: a 5-layer transformer of
34,560 weights, 36 KB. It reads every word as you type it. When a word is a
finger slip, the keyboard presses Backspace itself and retypes the word, a
few milliseconds after your space.

```
typed:     i think teh keybaord is becuase of my freind
on screen: i think the keyboard is because of my friend
```

The computer sees someone who typed, noticed and corrected. No app, no
driver, no permission: it works on anything the keyboard is plugged into.

Tried on one keyboard so far: a Keychron V1 (STM32L432 chip, 128 KB of
storage, 64 KB of memory).

## See it work

`web/` is a page that draws the keyboard opened up, so the model can be seen
at work. From the top of the picture:

- **The keys.** Type, or click one. A key you press goes down pale. A key
  the keyboard presses itself, to make a fix, turns vermilion.
- **Five boards under the keys**: the model's five layers, the first on top.
  Every one of the 34,560 weights is a pixel on its layer's board; zoom in
  and each can be read. A board is cut into 24 pads, lit by the 24 numbers
  that layer holds about the letter it just read.
- **The lines.** A key press runs down to the first layer and the layers
  light in turn. A fix runs up from the last layer to the keys it presses.
- **Beside it**: what you typed and what the computer got; arcs for where a
  layer looks back as it reads a letter (its attention); a bar per letter
  for how much that letter surprised the model; and, for a word that was
  judged, what the rule weighed.

![Zoomed in on the boards: each small square is one 8-bit weight](images/weights.png)

Nothing on the page is acted. It runs the firmware's own C, built as
WebAssembly, on the same weights and word list as the chip. With the real
keyboard plugged in, the page only watches: it tells your keys from the
keyboard's by their speed, about 4 ms apart. That mode has so far been
tried with simulated key timings, not with the keyboard.

```
cd keyboard/web
bun install
bun run dev          # the page, at the address it prints
```

## How it works

In the order things happen, on the keyboard's own chip, beside QMK, its
normal firmware.

1. **You press a letter.** The model reads it. It is a character model: it
   reads one letter per key press and holds only the word being typed, a
   space and up to 23 letters. From them it says how word-like the word is
   so far.
2. **You press space.** The word is over. If it is in the word list, it is
   left alone. The list is 20,000 words packed into 38 KB, about 16 bits a
   word.
3. **The word is not listed.** The keyboard finds the listed words one key
   press away (a letter missing, extra, wrong, or two swapped) that start
   with the same letter.
4. **It weighs them.** Each close word is weighed against keeping what you
   typed. How word-like the model found your word counts for keeping it.
5. **It fixes, or does not.** Only if the best close word is at least 50%
   likely to be right does the keyboard press Backspace and retype.
6. **You can take it back.** Fn + Backspace brings back the word as you
   typed it, and the keyboard then leaves that word alone.

The weights of the rule were fitted on real typos and on ordinary text mixed
at one slip in fifty words, so "50% likely" means what it says.

It only touches prose. A word must start after a space and end with a space,
or with a closing mark and then a space. Paths, addresses, identifiers,
words with a capital inside and anything ended by Enter are left alone, so a
password or a shell command is not changed. A capital in the middle of a
sentence counts as a name. After an arrow key or a shortcut, nothing is
examined until you have typed a space, because the keyboard cannot see where
the cursor went.

## What was measured

On the rule as built here, 20,000 words including the words in
`own-words.txt`:

| | |
|---|---|
| Real slips repaired (1,235 one-key typos people fixed in GitHub projects, the half not used for fitting) | 55.4% |
| Real slips changed to the wrong word | 3.5% |
| Made-up everyday slips repaired (4,000 words drawn from ordinary web text, one slip each) | 51.7% |
| Correct words changed, per 10,000 (334,000 words of web text the model and list never saw) | 16 |
| Of all changes, right, at one slip in fifty words | 83% |

The threshold is one number (`sure` in `train/rule.json`). At 0.7 it repairs
46.6% of real slips and changes 7.6 correct words per 10,000.

On the keyboard itself (the firmware types these out with Fn + Y), from the
build flashed on 28 Nov 2026:

| | |
|---|---|
| One letter through the model | 6.4 ms |
| One word looked up | 0.27 ms |
| Longest search for close words | 11 ms |
| Memory used | 43.0 KB of 64 KB |

The model's step has since been reorganised so the page can show where it
looks; the three timings and the memory have not been measured again. The
firmware as this repository builds it now is 125,432 bytes of 126,976
usable.

The model runs between key presses, so nothing waits for it. The simulator
(`firmware/sense/sim/`), run at those speeds, has each fix starting within
60 ms of the key that ended the word; a test checks that at three typing
speeds.

## What it gets wrong

- It repairs about half of slips, not all. It leaves a word alone when two
  fixes are equally good or the fix is a far-away key ("welcame").
- It fixes one slip per word. "frtnend" (two slips) is left alone.
- A real word the list lacks can be changed to a listed one ("immorality"
  to "immortality"). Put your own words in `own-words.txt`.
- It assumes a US QWERTY layout, on the keyboard and on the computer.
- The first word after plugging in, or after a shortcut, is not examined.
- Undo reaches only the last fix, and words taken back are forgotten when
  the keyboard is unplugged.
- A key held for more than 300 ms is treated as repeated by the computer,
  and the word it is in is left alone.

## Taking a fix back

Fn + Backspace undoes the last fix: the word comes back as you typed it,
and what you typed after it stays. The keyboard then leaves that word alone
until it is unplugged. It works until the next fix, for about 30 characters
of typing, and not after Enter, an arrow key or a shortcut, when the
keyboard no longer knows where the cursor is. It does not know about the
mouse: after clicking somewhere else, do not undo.

## Keys

| Key | Does |
|---|---|
| Fn + Backspace | Take back the last fix; that word is then left alone |
| Fn + Space | Turn fixing off or on |
| Fn + U | Type out the last six decisions and how sure each was |
| Fn + Y | Type out the chip's timings |

## Build it

You need `uv`, a C compiler for the tests, and `dfu-util` to flash.

```
cd keyboard/train
uv sync
uv run python corpus.py && uv run python corpus.py --mix     # text: about 1.2 GB, once
uv run python typo_test.py --build-open                      # the typo test
uv run python everyday.py --build                            # ordinary text to fit and score on
uv run python train_lm.py --name lm-float-250k-mix --float --text mix --minutes 120
uv run python train_lm.py --name lm-8bit-35k-copy --width 24 --bits 8 --text mix \
    --teacher lm-float-250k-mix --minutes 120
uv run python rule.py lm-8bit-35k-copy --fit                 # fit and score the rule
uv run pytest

cd ../firmware
./setup.sh                                                   # QMK and the ARM compiler, once
./build.sh                                                   # writes keychron_v1_ansi_encoder.bin
```

The two training runs take two hours each on an M2 Max; the small model
learns by copying the large one. The training runs are not in the repository;
the packed model and word list the page serves are, in `web/public/`.

## Flash it (Keychron V1)

Back up the factory firmware first; this is the only way back.

```
# unplug, hold Esc, plug in: the keyboard is now in update mode
dfu-util -a 0 -d 0483:df11 -s 0x08000000:131072 -U stock-backup.bin      # once
dfu-util -a 0 -d 0483:df11 -s 0x08000000:leave -D keychron_v1_ansi_encoder.bin
```

`dfu-util` hangs after "File downloaded successfully" because the keyboard
has already restarted; stop it then, not before. The chip's built-in loader
cannot be erased by this, so a bad build can always be replaced. Settings
saved by the factory firmware do not carry over.

## Your own words

`own-words.txt` is a list of words that are always in the keyboard's list:
names, jargon, anything you type that a general list lacks. They take the
place of the rarest words. After editing it, refit the rule and rebuild:

```
cd train && uv run python rule.py lm-8bit-35k-copy --fit
cd ../firmware && ./build.sh
```

## Another keyboard

Nothing in `firmware/sense/` knows which keyboard it is on. A board is a
folder under `boards/`:

```
boards/<board>/
  board.toml      which QMK keyboard, how much storage, how many words, which model
  keymap/         keymap.c, rules.mk, config.h for QMK
```

To add one:

1. Copy `boards/keychron_v1_ansi_encoder/` and set `qmk_keyboard` and
   `usable_flash` in `board.toml`.
2. Replace `keymap.c` with your keyboard's default keymap from QMK, then add
   what the V1's has: the four `SN_` keys on a layer, and the three hooks at
   the bottom of the file.
3. In `rules.mk`, keep the `SRC` line; the linker-script line is the V1's.
4. `./build.sh <board>`. It stops if the firmware is larger than
   `usable_flash`.

What a board needs: a chip QMK supports with a float unit (the model's
arithmetic uses it), about 80 KB of spare storage for this list and model,
and about 35 KB of spare memory. With less storage, lower `words`. With more
storage and memory, train a wider model, name it in `board.toml`, and raise
`SENSE_MAX_WIDTH` in `rules.mk` (see `firmware/sense/model.c`).

Only the V1 has been built and run. The simulator's timings and the 300 ms
held-key limit are the V1's and macOS's; measure your own with Fn + Y.

## Layout

```
own-words.txt     words that are always listed
boards/           one folder per keyboard
train/            Python: the reference rule, the model, the word list, the tests
  rule.py           the rule, its fit and its scores
  slips.py          kinds of finger slip and neighbouring keys
  wordlist.py       packs the word list
  model.py          the character model; train_lm.py trains it; export.py packs it
  corpus.py         downloads the text; typo_test.py and everyday.py build the tests
  firmware.py       writes the C tables and a board's data; web.py the page's
firmware/
  sense/            C: words.c (list), model.c (engine), sense.c (the fixer)
  sense/qmk/        the glue between QMK and the fixer
  sense/sim/        the keyboard and a computer simulated, for tests
  build.sh, setup.sh
web/              a page that shows it working, and runs the same code in a browser
images/           the pictures in this file, taken from that page
```
