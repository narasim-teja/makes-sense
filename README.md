# <img src="brand/mark.svg" width="32" height="32" alt=""> makes-sense

Small models in places where they make sense: inside the things you already
use, doing one useful job, without an app or a cloud.

The first one is a language model that lives in a keyboard. It completes
words, fixes typos, lights the keys you are likely to press next, and stops
you before you send a secret. Nothing is installed on the computer.

[Try it in the browser](https://huggingface.co/spaces/makes-sense/keyboard):
the page runs the keyboard's own C code and weights.

## Projects

| Folder | What | State |
|---|---|---|
| [keyboard/](keyboard/) | A 36 KB transformer in the firmware of a Keychron V1, the Gemma 4 E2B teacher trained for the same jobs, and the benchmark that scores both | Running on a real keyboard |

## Contributing

Ports to other keyboards and better models are welcome. Read
[CLAUDE.md](CLAUDE.md) first: it is short, and it is the bar a change is held
to. Every number in a README was measured; if you change behaviour, measure
it again and say how.

## Licence

[Apache-2.0](LICENSE). The QMK keymaps, the built firmware and the eval sets
have their own terms, listed in [NOTICE](NOTICE).
