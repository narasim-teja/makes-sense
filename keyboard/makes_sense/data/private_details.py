"""Whether a typed line holds someone's private detail: a credential, an email address or a phone number.

Typed training text comes from real people's messages, so a line holding one is dropped rather than trained on or
published. The guard's scanner (eval.secrets) covers cards, SSNs and well-known key formats; this adds the rest.
"""

from __future__ import annotations

import re

from makes_sense.eval.secrets import has_secret

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
# A run of digit groups is a phone number only when nothing numeric runs on (`157 102 1087 582`, an IP address).
_PHONE = re.compile(
    r"(?<![\w.-])(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}(?![\w-]|[ .]\d)"
    r"|(?<![\w.-])\+\d{1,3}(?:[ .-]?\d{2,5}){2,4}(?![\w-]|[ .]\d)"
)
# A credential after its name: `api_dev_key = "..."`, `"X-RapidAPI-Key", "..."`, `TOKEN: ...`. The value must hold
# a digit, so `token = forefront.Account.create(...)` is code, not a credential.
_NAMED = re.compile(
    r"(?i)(?:api[_-]?(?:[a-z]+[_-])?key|token|secret|passw(?:or)?d)(?![a-z])[\w-]*[\"']?\s*(?:[:=]|[\"']\s*,)\s*"
    r"[\"']?(?=[^\s\"']*\d)[A-Za-z0-9_\-./+=:]{16,}"
)
_BARE = re.compile(
    r"\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"  # a Telegram bot token
    r"|\bBearer\s+[A-Za-z0-9._~+/-]{16,}"
    r"|\bhf_[A-Za-z0-9]{30,}"
    r"|[\"'][A-Fa-f0-9]{32,}[\"']"  # a quoted hex key, passed as an argument
)
_URL_LOGIN = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]+@")


def has_private_detail(text: str) -> bool:
    return bool(
        has_secret(text)
        or _EMAIL.search(text)
        or _PHONE.search(text)
        or _NAMED.search(text)
        or _BARE.search(text)
        or _URL_LOGIN.search(text)
    )
