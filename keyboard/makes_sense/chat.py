"""A request to an OpenAI-compatible chat server, such as the vLLM that serves the teacher."""

from __future__ import annotations

import json
import time
import urllib.request

MAX_TOKENS = 24  # of a reply: more than any answer the keyboard could use
RETRIES = 3


def choices(base_url: str, model: str, messages: list[dict[str, str]], timeout: float, **options) -> list[dict]:
    """The server's choices for `messages`, with `options` (such as `temperature` and `seed`) in the request's body.
    A request that fails or takes over `timeout` seconds is sent again, RETRIES times in all."""
    body = {"model": model, "messages": messages, "max_tokens": MAX_TOKENS, **options}
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)["choices"]
        except OSError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")
