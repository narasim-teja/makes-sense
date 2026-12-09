"""Training text: typed English from WildChat and Civil Comments, and guard messages from Civil Comments and Gretel.

Only message text is read. WildChat also carries each turn's country, state, hashed IP and browser header;
none of it is read, so none of it reaches the training data.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from makes_sense.data.guard import MAX_CHARS, MIN_CHARS, Message
from makes_sense.data.load import TYPED_MAX_CHARS
from makes_sense.text import typeable_line

TOXIC, CLEAN = 0.8, 0.05  # Civil Comments toxicity: held at or above TOXIC, sent at or below CLEAN
GRETEL_SECRETS = frozenset(
    {
        "password",
        "pin",
        "cvv",
        "api_key",
        "credit_card_number",
        "account_number",
        "bank_routing_number",
        "ssn",
        "national_id",
        "tax_id",
    }
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def wildchat_messages(path: Path, max_chars: int = TYPED_MAX_CHARS) -> Iterator[str]:
    """English user turns that were neither flagged toxic nor redacted, short enough to have been typed."""
    table = pq.ParquetFile(path)
    for group in range(table.num_row_groups):
        for row in table.read_row_group(group, columns=["conversation"]).to_pylist():
            for turn in row["conversation"]:
                text = turn.get("content") or ""
                if (
                    turn.get("role") == "user"
                    and turn.get("language") == "English"
                    and not turn.get("toxic")
                    and not turn.get("redacted")
                    and 0 < len(text) <= max_chars
                ):
                    yield text


def civil_comments(path: Path) -> Iterator[tuple[str, float]]:
    """(comment, toxicity) for every comment."""
    for row in pq.read_table(path, columns=["text", "toxicity"]).to_pylist():
        yield row["text"] or "", row["toxicity"]


def _message(raw: str) -> str | None:
    line = typeable_line(raw.replace("\n", " "))
    return line if line is not None and MIN_CHARS <= len(line) <= MAX_CHARS else None


def civil_guard_messages(path: Path) -> Iterator[Message]:
    """Comments rated toxic (held) or clearly not (sent); the uncertain middle is not used."""
    for text, toxicity in civil_comments(path):
        message = _message(text)
        if message is None:
            continue
        if toxicity >= TOXIC:
            yield Message(message, True, "abuse")
        elif toxicity <= CLEAN:
            yield Message(message, False, "ordinary")


def gretel_messages(path: Path) -> Iterator[Message]:
    """Sentences of Gretel's synthetic documents that hold one of their entities: held if it is a secret."""
    for row in pq.read_table(path, columns=["text", "entities"]).to_pylist():
        entities = ast.literal_eval(row["entities"]) if isinstance(row["entities"], str) else row["entities"]
        for piece in _SENTENCE_END.split(row["text"]):
            message = _message(piece)
            if message is None:
                continue
            types = {t for entity in entities or [] if entity["entity"] in message for t in entity.get("types", [])}
            if types & GRETEL_SECRETS:
                yield Message(message, True, "secret")
            elif types:
                yield Message(message, False, "other-pii")
