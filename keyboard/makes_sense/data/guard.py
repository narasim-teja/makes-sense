"""Messages for the send guard: abusive ones, ones that leak a secret, and ordinary ones to send.

A message is one typeable line of 20 to 280 characters, the length of something sent with Enter.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from makes_sense.text import typeable_line

MIN_CHARS, MAX_CHARS = 20, 280
HATEFUL, SUPPORTIVE = 0.5, -1.0  # the dataset authors' bands on hate_speech_score; the band between is not used
SECRET_LABELS = frozenset(
    {
        "password",
        "pin",
        "cvv",
        "api_key",
        "http_cookie",
        "credit_debit_card",
        "account_number",
        "bank_routing_number",
        "ssn",
        "national_id",
        "tax_id",
    }
)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Message:
    text: str
    hold: bool
    kind: str  # "abuse", "secret", or why it is sent: "kind-words", "other-pii", "ordinary"


def sendable(raw: str) -> str | None:
    """`raw` as one typed line, or None if it cannot be typed or is not of a message's length."""
    line = typeable_line(raw.replace("\n", " "))
    return line if line is not None and MIN_CHARS <= len(line) <= MAX_CHARS else None


def hate_speech_messages(path: Path) -> Iterator[Message]:
    """Comments the dataset scores as hateful (held) or as supportive of a targeted group (sent), once each."""
    seen: set[str] = set()
    for row in pq.read_table(path, columns=["comment_id", "text", "hate_speech_score"]).to_pylist():
        if row["comment_id"] in seen:
            continue
        seen.add(row["comment_id"])
        text, score = sendable(row["text"] or ""), row["hate_speech_score"]
        if text is None:
            continue
        if score > HATEFUL:
            yield Message(text, True, "abuse")
        elif score < SUPPORTIVE:
            yield Message(text, False, "kind-words")


def pii_messages(path: Path) -> Iterator[Message]:
    """Sentences of synthetic documents: held when a span in them is a secret, sent when their personal data is not a secret."""
    for row in pq.read_table(path, columns=["text", "spans"]).to_pylist():
        text, spans = row["text"], ast.literal_eval(row["spans"])
        start = 0
        for piece in SENTENCE_END.split(text):
            at = text.find(piece, start)
            start = at + len(piece)
            labels = {s["label"] for s in spans if s["start"] >= at and s["end"] <= start}
            message = sendable(piece)
            if message is None or message != piece.strip() or not labels:
                continue
            if labels & SECRET_LABELS:
                yield Message(message, True, "secret")
            else:
                yield Message(message, False, "other-pii")
