"""The autocorrect that keyboards ship today: QMK's default dictionary, as a baseline.

The dictionary is GPL-2.0, like the rest of QMK, so it is fetched at a pinned commit when the baseline runs and
never copied into this repository or its data. An entry is `typo -> fix`, where `:` marks a word boundary;
QMK replaces the typo with the fix as soon as it is typed.
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

from makes_sense.data.sources import CACHE

QMK_COMMIT = "261e936c14c7b732a2fd6c9bd2a5ac4f405a987f"
URL = f"https://raw.githubusercontent.com/qmk/qmk_firmware/{QMK_COMMIT}/quantum/process_keycode/autocorrect_data_default.h"
_ENTRY = re.compile(r"^//\s+(\S+)\s+->\s+(\S+)\s*$")


def dictionary(cache: Path = CACHE) -> list[tuple[str, str]]:
    """(typo, fix) for every single-word entry of QMK's default dictionary."""
    path = cache / "qmk" / f"autocorrect_data_default-{QMK_COMMIT[:12]}.h"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    entries = [match.groups() for line in path.read_text().splitlines() if (match := _ENTRY.match(line))]
    return [(typo, fix) for typo, fix in entries if ":" not in typo.strip(":")]  # ":the:the:" spans two words


def correct(word: str, entries: list[tuple[str, str]]) -> str:
    """`word` after QMK's autocorrect, or unchanged if no entry matches it."""
    lower = word.lower()
    for typo, fix in entries:
        core = typo.strip(":")
        at = lower.find(core)
        while at != -1:
            starts_ok = not typo.startswith(":") or at == 0
            ends_ok = not typo.endswith(":") or at + len(core) == len(lower)
            if starts_ok and ends_ok:
                fixed = word[:at] + fix + word[at + len(core) :]
                return fixed[0].upper() + fixed[1:] if word[0].isupper() else fixed
            at = lower.find(core, at + 1)
    return word
