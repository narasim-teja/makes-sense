"""Turning raw text into lines a person could type on a US keyboard.

The keyboard forgets what was typed when Enter is pressed, so a line is the unit everything works on:
a benchmark item's context never reaches back past the start of its line.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

# Characters that arrive in text but are typed as plain ASCII.
_PLAIN = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "…": "...",
        " ": " ",
        "\t": " ",
    }
)
_TYPEABLE = re.compile(r"[ -~]*")  # printable ASCII, space to tilde
_SPACES = re.compile(r" {2,}")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_FIXABLE = re.compile(r"(?:(?<=^)|(?<= ))[A-Za-z]{2,}(?= )")


def fixable_words(line: str) -> list[re.Match[str]]:
    """Words a typo fixer is asked about: two letters or more, nothing but letters, and a space on each side
    (or the line's start before). A word glued to punctuation, as in `(word` or `re-use`, is not one."""
    return list(_FIXABLE.finditer(line))


def typeable_line(line: str) -> str | None:
    """`line` as typed on a US keyboard, or None if it holds a character that keyboard cannot type."""
    line = _SPACES.sub(" ", line.translate(_PLAIN)).strip()
    return line if line and _TYPEABLE.fullmatch(line) else None


def typeable_lines(texts: Iterable[str], min_chars: int = 20) -> Iterator[str]:
    """Every typeable line of at least `min_chars` characters in `texts`, in order."""
    for text in texts:
        for raw in text.splitlines():
            line = typeable_line(raw)
            if line is not None and len(line) >= min_chars:
                yield line
