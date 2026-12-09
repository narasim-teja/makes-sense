"""Single edits of a word: the candidates a typo fixer weighs, and the test for a word that is another's typo."""

from __future__ import annotations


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
