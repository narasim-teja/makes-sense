"""The US QWERTY layout: which letter keys touch which.

Everything that reasons about finger slips assumes this layout, on the keyboard and on the computer.
"""

from __future__ import annotations

LETTERS = "abcdefghijklmnopqrstuvwxyz"
ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
ROW_SHIFT = (0.0, 0.25, 0.75)  # how far each row sits to the right of the top one, in keys


def _touching() -> dict[str, str]:
    """For each letter, the letters whose keys touch its key."""
    spots = {key: (row, column + ROW_SHIFT[row]) for row, keys in enumerate(ROWS) for column, key in enumerate(keys)}
    return {
        key: "".join(
            other
            for other, (other_row, other_x) in spots.items()
            if other != key and abs(other_row - row) <= 1 and abs(other_x - x) <= 1.1
        )
        for key, (row, x) in spots.items()
    }


NEIGHBOURS = _touching()


def neighbours(letter: str) -> str:
    """The letters on keys next to `letter`'s key (lower case); empty for anything but a letter."""
    return NEIGHBOURS.get(letter.lower(), "")
