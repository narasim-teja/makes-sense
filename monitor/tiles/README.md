# tiles: four small worlds and the model that runs them

Mountain, desert, island and snowfield: weather, soil, plants and animals on a
strip of land 80 columns wide. This package holds the rule that makes the
worlds, the model that learns the rule, the model's integer form, and the
picture. The C on the monitor and on the page matches the integer model here
(`tiles/ecointeger.py`) bit for bit.

## What the model is

One network for all four climates, 104,611 numbers: 103,680 weights and 931 biases. It is never told which
world it is in. Each step it reads

- the climate as 8 numbers (rain, storms, warmth, drying...) and each of the
  four species as 11 (speed, sight, hunger, whether it hunts...);
- the state: the weather and the lake, 80 columns (moisture, plant, growth,
  health, snow) and 16 animal slots;
- the time of day and of year, the button, and the step's random draws.

It gives the changes of the weather and the lake, what a third of the columns
become, and what each animal does (graze, rest, flee, hunt; which way, how
far, how much it eats), then what becomes of it (caught, gone, a parent) and
who arrives. Changes are numbers. Decisions are classes, drawn from their
probabilities, so rare events keep their rates.

| Part | Reads | Numbers |
|---|---|---|
| `glob` | the weather; it also gives 32 numbers that every other part reads | 27,812 |
| `col1`, `col2`, `col_out`, `col_kind` | the columns, a convolution along the land | 37,481 |
| `body`, `do`, `come`, `fate` | an animal slot and what it senses: the nearest hunter, prey and kin | 39,318 |

What the world is stays code (`ecomodel.Student.step`): a bite comes off the
plant it was taken from, a newborn stands beside its parent.

## Modules

| Module | Job |
|---|---|
| `tiles/garden.py` | The land and the buttons: its columns, its ground from a seed, the lake's edge, and the hash every draw comes from. |
| `tiles/ecosystem.py` | The rule that makes the worlds, the model's teacher: climates, species, one step of many worlds. |
| `tiles/ecomodel.py` | The model in floating point: what it senses, the network and its step. |
| `tiles/ecoloss.py` | What it is taught, and its loss. |
| `tiles/ecoeval.py` | Its worlds beside the rule's, over years. |
| `tiles/chip/`, `c/` | The shared C and what it is built from, for any display. |
| `tiles/ecolearn.py` | Training, and loading a trained run. |
| `tiles/dynamics.py` | How a network is given a draw and a share so that thresholds near 0 are easy to learn. |
| `tiles/integer.py` | Integer arithmetic: requantisation, layers, decisions in the log domain. |
| `tiles/ecointeger.py` | The model in integers: the reference its C matches. |
| `tiles/ecostart.py` | A new world from a 24-bit seed, in integers. |
| `tiles/play.py` | The integer model playing worlds, with what the picture keeps beside their state. |
| `tiles/worlds.py` | The picture's rule: a world's state to 480 x 270 pixels, each a named ink. |
| `tiles/landscape.py` | The layers every world shares: sky, far land, water, ground, small plants, rain. |
| `tiles/atlas.py` | What each world looks like: its peaks, plants, animals and colours, as data. |
| `tiles/skins.py`, `tiles/gait.py` | The animals as pixels, and how they follow the state without sliding. |
| `tiles/light.py` | The inks' colours by daylight, twilight and rain. |
| `tiles/canvas.py` | The picture in the overlay's cells of four colours, and the order glyphs are written in. |
| `tiles/live.py` | Palette groups made for a moment, for cells no fitted group draws well. |
| `tiles/palette.py` | Each world's palette groups (`world_groups.json`); `tiles/palette_fit.py` fits them. |

## Train

The trained checkpoint is not in this repository. Only its integer form is:
`../web/public/model.bin`, 147,492 bytes with its tables.

```
uv run python -m tiles.ecolearn OUT --steps 40000     # OUT: a folder for the run
uv run python -m tiles.ecolearn --help                # every setting
```

There is no dataset. The teacher and the model run worlds side by side, and the
teacher says what it would have done in every state either one reaches. For
its last 35% the model trains with the chip's rounding. It uses an NVIDIA GPU or a
Mac's if there is one, and the CPU if not; `--device` picks. The run behind
`model.bin` took 40,000 steps in 3,826 seconds on a Mac's GPU, by its own log.

To see your own run on the page, `uv run python -m tiles.chip.page OUT` packs it.
That replaces `../web/public/model.bin`, the model everything else here uses.

## Score

A good step can still lead to a dead world, so the test is to let worlds live. This
runs the same lands for two of their years under the rule and under the integer
model, with the buttons pressed along the way:

```
uv run python -m tiles.ecoeval                  # the kept model, on lands no training draws
uv run python -m tiles.ecoeval --help           # another run, other lands, more years
```

The rule draws lots, so it also runs a second time with other luck. That shows how
far the numbers move by chance. These are means a land, over 32 lands in each
climate (11 minutes on a 12-core Mac). Each cell is the rule, the rule with other
luck, the model:

| | Mountain | Desert | Island | Snowfield | Hills, never trained on |
|---|---|---|---|---|---|
| Prey caught a year | 9.95 / 10.30 / 10.22 | 6.14 / 6.55 / 5.16 | 12.45 / 12.03 / 11.06 | 11.64 / 11.14 / 11.39 | 18.86 / 18.31 / 17.45 |
| Hunters | 1.17 / 1.22 / 1.25 | 1.43 / 1.46 / 1.29 | 1.14 / 1.11 / 1.06 | 1.51 / 1.52 / 1.58 | 1.53 / 1.44 / 1.48 |
| Small grazers | 4.95 / 4.72 / 4.93 | 3.95 / 4.15 / 4.09 | 5.55 / 5.41 / 6.36 | 6.80 / 6.38 / 6.54 | 7.51 / 8.15 / 7.22 |
| Large grazers | 5.96 / 6.01 / 5.90 | 7.33 / 7.03 / 7.42 | 5.04 / 5.26 / 3.87 | 2.75 / 2.93 / 2.92 | 3.20 / 2.44 / 3.19 |
| Flyers | 0.20 / 0.20 / 0.26 | 0.27 / 0.26 / 0.28 | 0.37 / 0.35 / 0.45 | 0.52 / 0.53 / 0.61 | 0.31 / 0.29 / 0.31 |
| Plants | 53.6 / 53.4 / 52.8 | 57.2 / 56.9 / 56.0 | 36.1 / 36.1 / 35.7 | 49.5 / 49.5 / 49.0 | 50.6 / 50.8 / 50.1 |
| Plant growth | 36.8 / 35.6 / 35.6 | 43.0 / 42.0 / 41.6 | 29.6 / 29.7 / 29.9 | 28.6 / 28.3 / 28.7 | 42.0 / 42.7 / 42.0 |

Plants and their growth stay close to the rule. The model catches less prey in
every climate but the mountains, 6% less on average. On an earlier set of 160 lands
(`--first 5000`), which training may have drawn from, it caught 14% less. It keeps
about 14% more flyers, and on the island too many small grazers and too few large ones.

The hills are a climate training keeps away from (`ecosystem.HILLS`), made by the
same rule from other numbers.

## From floats to integers

`ecointeger.quantize` turns a trained run into integers:

- 74,336 weights in 8 bits, and 29,344 in 16: the weather's network and every
  output, where 8-bit rounding would bias slow changes;
- hidden values in 8 bits, over the ranges watched in training;
- the state in 32 bits, and no product or sum past 32 bits.

Training rounds its weights exactly as `quantize` does (`ecointeger.align`), so
the integers need no correction afterwards. `../displays/hp_m27f` packs them for
the chip and the page.

## Checks

```
uv run ruff format . && uv run ruff check . && uv run pytest
```

The tests hold the integer model to the float one, input by input. They need no
trained run. The C is held to this package by the tests here and,
on the chip's own code, in `../displays/hp_m27f`.

After changing a world's inks, shapes or colours, fit its palette again. This
needs a trained run:

```
uv run python -m tiles.palette_fit [WORLD ...]
```
