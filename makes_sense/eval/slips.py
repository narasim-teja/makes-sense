"""Made-up finger slips: one wrong, missing, extra or swapped key in a word.

The odds below are assumptions, not measurements. The benchmark also scores real slips, so a result
never rests on these odds alone.
"""

from __future__ import annotations

from random import Random

from makes_sense.layout import LETTERS, neighbours

WRONG, MISSING, EXTRA, SWAPPED = "wrong", "missing", "extra", "swapped"
KIND_ODDS = {WRONG: 0.30, MISSING: 0.25, EXTRA: 0.20, SWAPPED: 0.25}
NEIGHBOUR_CHANCE = 0.85  # a wrong or extra key is usually one next door
DOUBLED_CHANCE = 0.4  # otherwise an extra key repeats the letter typed


def _same_case(letter: str, like: str) -> str:
    return letter.upper() if like.isupper() else letter


def _wrong_key(letter: str, rng: Random) -> str:
    near = neighbours(letter)
    if near and rng.random() < NEIGHBOUR_CHANCE:
        return _same_case(rng.choice(near), letter)
    return _same_case(rng.choice([other for other in LETTERS if other != letter.lower()]), letter)


def slip(word: str, rng: Random) -> tuple[str, str]:
    """`word` with one finger slip in a letter after its first, and the kind of slip.

    The first letter is kept: people rarely slip on it, and a fixer may rely on it. The result always
    differs from `word`; a swap of two equal letters falls back to a wrong key.
    """
    if len(word) < 2:
        raise ValueError(f"a slip needs a word of two letters or more, got {word!r}")
    kind = rng.choices(list(KIND_ODDS), weights=list(KIND_ODDS.values()))[0]
    at = rng.randrange(1, len(word))
    if kind == SWAPPED and at + 1 < len(word) and word[at].lower() != word[at + 1].lower():
        return word[:at] + word[at + 1] + word[at] + word[at + 2 :], kind
    if kind == MISSING and len(word) > 2:
        return word[:at] + word[at + 1 :], kind
    if kind == EXTRA:
        extra = word[at] if rng.random() < DOUBLED_CHANCE else _wrong_key(word[at], rng)
        return word[:at] + extra + word[at:], kind
    return word[:at] + _wrong_key(word[at], rng) + word[at + 1 :], WRONG
