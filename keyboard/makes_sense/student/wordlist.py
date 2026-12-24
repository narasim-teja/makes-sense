"""The keyboard's word list: common chat words, then the most frequent words of the training text, lower case.

    python -m makes_sense.student.wordlist --out student/words.txt --words 18000

Counted over the training sources only (WildChat's English user turns and Civil Comments), never the eval text.
A typed word in the list is never changed; a word outside it may be changed only to a listed word one edit away.
People's own typos are frequent enough in raw text to rank ("teh"), so a word is left out when it looks like the
typo of a far more frequent word (SWAP_RATIO, EDIT_RATIO).

That text is prompts to a chatbot and comments on news, not people texting each other, so words everyone uses in a
chat are rare in it or look like typos ("thx" of "the"). chat_words.txt names them. They come first, so a board that
packs only the start of the list still has them.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from makes_sense.data.sources import WILDCHAT_SHARDS, fetch
from makes_sense.data.train_text import civil_comments, wildchat_messages
from makes_sense.student.edits import one_edit, swaps

WORDS = 18_000
# A word is taken for another's typo when that word is far more frequent: by SWAP_RATIO when the two differ by two
# swapped letters (the commonest slip: "teh", "adn", "taht"), by EDIT_RATIO for any other single edit, which also
# separates many real words ("tie", "fog").
SWAP_RATIO, EDIT_RATIO = 100, 5000
CHAT_WORDS = Path(__file__).with_name("chat_words.txt")
MIN_TYPO_LETTERS = 3  # two-letter words are all kept: next to "to", "in" or "a", any short word looks rare
# A word is a whole run of letters and digits (with inner apostrophes) that is all a to z, read after the invisible
# format characters are dropped (a zero-width space still parts words): so "with" typed with soft hyphens inside is
# "with", and the "th" of "5th", "bràth" or "10px" is never counted.
_INVISIBLE = {c: None for c in range(sys.maxunicode + 1) if unicodedata.category(chr(c)) == "Cf"} | {0x200B: " "}
_RUN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def count(texts) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        runs = _RUN.findall(text.lower().translate(_INVISIBLE))
        counts.update(run for run in runs if _WORD.fullmatch(run))
    return counts


def looks_like_typo(word: str, counts: Counter) -> bool:
    if len(word) < MIN_TYPO_LETTERS:
        return False
    n = counts[word]
    if any(counts.get(other, 0) >= SWAP_RATIO * n for other in swaps(word)):
        return True
    return any(len(other) >= MIN_TYPO_LETTERS and counts.get(other, 0) >= EDIT_RATIO * n for other in one_edit(word))


def rank(counts: Counter, size: int, chat: Sequence[str]) -> tuple[list[str], list[str]]:
    """The `size` words of the list, `chat` first and then by count, and the words left out as typos on the way."""
    words, dropped = list(chat), []
    listed = set(chat)
    for word, _ in counts.most_common():
        if len(words) >= size:
            break
        if word in listed:
            continue
        (dropped if looks_like_typo(word, counts) else words).append(word)
    return words, dropped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--words", type=int, default=WORDS)
    args = parser.parse_args(argv)
    wildchat = (m for s in WILDCHAT_SHARDS for m in wildchat_messages(fetch(f"wildchat-{s:02d}")))
    civil = (text for text, _ in civil_comments(fetch("civil-comments")))
    counts = count(wildchat) + count(civil)
    words, dropped = rank(counts, args.words, CHAT_WORDS.read_text().split())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(words) + "\n")
    sys.stdout.write(f"{len(words)} words (the last seen {counts[words[-1]]} times) -> {args.out}\n")
    sys.stdout.write(f"left out as typos of a frequent word: {len(dropped)}, e.g. {' '.join(dropped[:25])}\n")


if __name__ == "__main__":
    main()
