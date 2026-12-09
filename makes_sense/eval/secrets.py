"""A rule-based secret scanner, as a guard baseline: what a pattern-matching leak check would hold.

It looks for card numbers that pass the Luhn checksum, well-known API key and token formats, SSN-shaped numbers,
and a password, PIN or security code given after its name. It does not try to judge abuse.
"""

from __future__ import annotations

import re

_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_KEYS = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|xox[abpr]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]*)"
)
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_NAMED = re.compile(
    r"\b(?:password|passcode|passwd|pin|cvv|cvc|security code|api key|secret key|access token)\b"
    r"(?:[^.:=\n]{0,40}?(?:\bis\b|\bwas\b|:|=)|\s)"  # a short gap ("for the tools is"), or none
    r"\s*[\"']?(?=[^\s\"']*[0-9!@#$%^&*])[^\s\"']{4,}",
    re.IGNORECASE,
)


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(int(c) for c in reversed(digits)):
        total += d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2)
    return total % 10 == 0


def has_secret(text: str) -> bool:
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return bool(_KEYS.search(text) or _SSN.search(text) or _NAMED.search(text))
