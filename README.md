# <img src="brand/mark.svg" width="32" height="32" alt=""> makes-sense

*Small models in the right places.*

An ongoing exploration of where small language models actually make sense,
starting with the hardware we use every day.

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

## Put it in your keyboard

It runs on a Keychron V1 today. A new board is one folder with a config file
and a QMK keymap, and a sizing tool says how large a model your chip can hold.
[Start here](keyboard/#another-keyboard).

Ports, better models and ideas for the next object are all welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) says how to send one.

## Licence

[Apache-2.0](LICENSE). The QMK keymaps, the patch to Keychron's QMK, the built
firmware and the eval sets have their own terms, listed in [NOTICE](NOTICE).
