# <img src="brand/mark.svg" width="32" height="32" alt=""> makes-sense

*Small models in the right places.*

Exploring how much intelligence fits in the hardware we already use, with
nothing added.

## 01 / keyboard

[![There is a language model in this keyboard: the keys lifted off, and under them the five layers of the transformer in its firmware](keyboard/images/page.webp)](https://huggingface.co/spaces/makes-sense/keyboard)

A 5-layer transformer running inside a mechanical keyboard, on the keyboard's
own chip. The model is 36 KB. The chip has 64 KB of RAM and runs at 80 MHz.

It finishes your words, fixes your typos, lights the keys you are likely to
press next, and holds Enter when it spots a secret in your message. Nothing is
installed on the computer.

It also beats the spell checker built into macOS on all five of our completion
and typo-fixing tests, counted in keystrokes saved.

[Writeup and live demo](https://huggingface.co/spaces/makes-sense/keyboard) ·
[Code](keyboard/) ·
[Model](https://huggingface.co/makes-sense/keyboard-36kb) ·
[Evals](https://huggingface.co/datasets/makes-sense/keyboard-eval)

The demo runs the keyboard's own C code and weights in your browser. The
[keyboard folder](keyboard/) has everything behind it: the firmware, the
training, the benchmark, and what it still gets wrong.

## 02 / monitor

[![There is a small living world in this monitor: the monitor pulled apart at sunset, its glass, land, water, mountains and sky, then the chip and the four boards of the model](monitor/images/open.webp)](https://huggingface.co/spaces/makes-sense/monitor)

A 105K-parameter world model running inside a monitor, on the monitor's own
chip. The model and its world fit in 22 KB of RAM. The chip runs at 345 MHz.

Four small worlds live in there. The model decides the weather, what grows and
what every animal does, about four times a second, and the monitor draws it with
the hardware meant for its menu. Nothing is added to the monitor.

It runs on an HP M27f today. The page runs the monitor's own C code and weights
in your browser, and opens the monitor down to a pixel for every weight.

[Writeup and live demo](https://huggingface.co/spaces/makes-sense/monitor) ·
[Code](monitor/) ·
[Model](https://huggingface.co/makes-sense/monitor-105k) ·
[Evals](monitor/tiles/README.md#score)

## Put it in your keyboard

It runs on a Keychron V1 today. A new board is one folder with a config file
and a QMK keymap, and a sizing tool says how large a model your chip can hold.
[Start here](keyboard/#another-keyboard).

## Put it in your monitor

This is a harder port, because writing a monitor's flash can brick it. **Back up
your monitor's own firmware before you write anything to it**, and check the copy.
You can do the first half on your computer: the worlds are the same C on every
display, and a small example is there to copy. [Start here](monitor/PORTING.md).

Ports, better models and ideas for the next object are all welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) says how to send one.

## Licence

[Apache-2.0](LICENSE). The QMK keymaps, the patch to Keychron's QMK, built
firmware and the eval sets have their own terms, listed in [NOTICE](NOTICE).
