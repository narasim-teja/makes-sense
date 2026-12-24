"""Loaders: typed text from each source, and real typos mined from commits that fixed them.

A real typo is one word that a "fix typo" commit changed by one or two letters, with nothing else on its line
changed. Each keeps the repository, commit and license it came from.
"""

from __future__ import annotations

import difflib
import gzip
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from makes_sense.text import typeable_line

TYPED_MAX_CHARS = 600  # a longer message is more likely pasted than typed
PERMISSIVE = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc0-1.0",
        "unlicense",
        "0bsd",
        "zlib",
        "artistic-2.0",
    }
)
TYPO_COMMIT = re.compile(r"\b(typos?|spelling|misspell\w*|spelt)\b", re.IGNORECASE)
_BARE = re.compile(r"[A-Za-z]+")


def oasst2_messages(path: Path, max_chars: int = TYPED_MAX_CHARS) -> Iterator[str]:
    """English messages people wrote as the prompter in OpenAssistant, short enough to have been typed."""
    with gzip.open(path, "rt") as rows:
        for line in rows:
            row = json.loads(line)
            if row.get("role") == "prompter" and row.get("lang") == "en" and not row.get("deleted"):
                text = row.get("text") or ""
                if 0 < len(text) <= max_chars:
                    yield text


def commit_rows(path: Path) -> Iterator[dict]:
    """CommitPackFT rows under a permissive license."""
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            if row.get("license") in PERMISSIVE:
                yield row


def commit_subjects(rows: Iterable[dict]) -> Iterator[str]:
    for row in rows:
        yield row["subject"]


def edit_distance(a: str, b: str) -> int:
    """Insertions, deletions, substitutions and swaps of two neighbouring letters (optimal string alignment)."""
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(rows[-1][j] + 1, row[j - 1] + 1, rows[-1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], rows[-2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1]


@dataclass(frozen=True)
class RealTypo:
    line: str  # the corrected line
    start: int  # where the word starts in it
    typed: str  # the word as it was committed
    truth: str  # the word as the fix changed it to
    repo: str
    commit: str
    license: str


def _one_word_fix(old: str, new: str) -> tuple[int, str, str] | None:
    """(start in `new`, old word, new word) when the two lines differ in one bare word followed by a space."""
    old_tokens, new_tokens = list(re.finditer(r"\S+", old)), list(re.finditer(r"\S+", new))
    if len(old_tokens) != len(new_tokens):
        return None
    changed = [(o, n) for o, n in zip(old_tokens, new_tokens, strict=True) if o.group() != n.group()]
    if len(changed) != 1:
        return None
    o, n = changed[0]
    typed, truth = o.group(), n.group()
    if not (_BARE.fullmatch(typed) and _BARE.fullmatch(truth)) or new[n.end() : n.end() + 1] != " ":
        return None
    if min(len(typed), len(truth)) < 2 or typed.lower() == truth.lower() or edit_distance(typed, truth) > 2:
        return None
    return n.start(), typed, truth


COMMENT = re.compile(r"(#|//|/\*|\*|--)\s")  # a line of a comment, in the code files read


def real_typos(rows: Iterable[dict], comments_only: bool = False) -> Iterator[RealTypo]:
    """One-word typo fixes from commits whose subject or message says they fix a typo or spelling.

    With `comments_only`, for source code, only lines that start as a comment count: those are typed prose,
    where an identifier renamed in code is not.
    """
    for row in rows:
        if not TYPO_COMMIT.search(f"{row['subject']}\n{row['message']}"):
            continue
        old_lines, new_lines = row["old_contents"].splitlines(), row["new_contents"].splitlines()
        matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op != "replace" or i2 - i1 != j2 - j1:
                continue
            for old, new in zip(old_lines[i1:i2], new_lines[j1:j2], strict=True):
                line = typeable_line(new)
                if line is None or line != new.strip() or (comments_only and not COMMENT.match(line)):
                    continue
                found = _one_word_fix(old.strip(), line)
                if found:
                    start, typed, truth = found
                    yield RealTypo(
                        line, start, typed, truth, row["repos"].split(",")[0], row["commit"], row["license"]
                    )
