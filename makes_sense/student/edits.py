"""Single edits of a word: the candidates a typo fixer weighs, the kind of slip each one is, and the test for a
word that is another's typo."""

from __future__ import annotations

from makes_sense.layout import neighbours

# What a finger did to turn the meant word into the typed one.
NEAR_KEY = "near-key"  # one letter replaced by a key next to it
FAR_KEY = "far-key"  # one letter replaced by any other
SWAPPED = "swapped"  # two neighbouring letters swapped
MISSING = "missing"  # one letter left out
DOUBLED = "doubled"  # a letter typed twice
EXTRA_NEAR = "extra-near"  # an extra letter whose key touches a letter beside it
EXTRA_FAR = "extra-far"  # any other extra letter
EDIT_KINDS = (NEAR_KEY, FAR_KEY, SWAPPED, MISSING, DOUBLED, EXTRA_NEAR, EXTRA_FAR)


def swaps(word: str) -> set[str]:
    """Every string that swaps two neighbouring letters of `word`."""
    return {word[:i] + word[i + 1] + word[i] + word[i + 2 :] for i in range(len(word) - 1)} - {word}


def one_edit(word: str, letters: str = "abcdefghijklmnopqrstuvwxyz'") -> set[str]:
    """Every string one deletion, swap of neighbours, substitution or insertion away from `word`."""
    cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return (
        {a + b[1:] for a, b in cuts if b}
        | {a + b[1] + b[0] + b[2:] for a, b in cuts if len(b) > 1}
        | {a + c + b[1:] for a, b in cuts if b for c in letters}
        | {a + c + b for a, b in cuts for c in letters}
    ) - {word}


def edit_kind(meant: str, typed: str) -> str:
    """The kind of slip (one of EDIT_KINDS) that turns `meant` into `typed`, on the US layout.

    An extra letter that repeats the one before it is DOUBLED even where a key next to it could also explain it.
    Raises ValueError when `typed` is not one edit away from `meant`.
    """
    at = next((i for i, (a, b) in enumerate(zip(meant, typed, strict=False)) if a != b), min(len(meant), len(typed)))
    if len(typed) == len(meant) and at < len(meant):
        if typed[at + 1 :] == meant[at + 1 :]:
            return NEAR_KEY if typed[at] in neighbours(meant[at]) else FAR_KEY
        if typed[at : at + 2] == meant[at : at + 2][::-1] and typed[at + 2 :] == meant[at + 2 :]:
            return SWAPPED
    if len(typed) == len(meant) - 1 and typed[at:] == meant[at + 1 :]:
        return MISSING
    if len(typed) == len(meant) + 1 and typed[at + 1 :] == meant[at:]:
        extra, beside = typed[at], typed[max(at - 1, 0) : at] + typed[at + 1 : at + 2]
        if at and extra == typed[at - 1]:
            return DOUBLED
        return EXTRA_NEAR if any(extra in neighbours(letter) for letter in beside) else EXTRA_FAR
    raise ValueError(f"{typed!r} is not one edit away from {meant!r}")
