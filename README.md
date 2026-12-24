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

MIT, except the QMK keymap files, which are GPL like the QMK files they come
from. See [LICENSE](LICENSE). The eval sets are cut from public datasets and
keep their sources' licences, listed in [keyboard/](keyboard/#data).
