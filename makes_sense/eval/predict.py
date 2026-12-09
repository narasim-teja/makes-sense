"""Run a model or a baseline over benchmark items and write what the keyboard would do with each.

    python -m makes_sense.eval.predict --items items.jsonl --backend openai --base-url http://localhost:8000/v1 \
        --model gemma --seed 1 --out preds.jsonl
    python -m makes_sense.eval.predict --items items.jsonl --backend macos --out preds.jsonl   # macOS only

Backends:
  null    never suggests and never changes a word: the zero every other score is measured against.
  openai  any OpenAI-compatible chat server (vLLM serves base and tuned Gemma this way), greedy decoding; on
          `guard` it also records `p_hold`, the model's probability of HOLD against SEND at its first token.
  macos   the spell checker built into macOS: its automatic correction for `fix`, its word completion for
          `complete` (inside a word only; it offers nothing after a space).
  qmk     QMK's default autocorrect dictionary, what keyboards ship today: `fix` only, silent on `complete`.
  regex   a rule-based secret scanner (secrets.py): `guard` only, holding what it finds a secret in.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from makes_sense.eval import qmk
from makes_sense.eval.items import Item, read_items
from makes_sense.eval.secrets import has_secret
from makes_sense.tasks import FIX, GUARD, HOLD, SEND, last_word, messages, read_reply

MAX_TOKENS = 24
RETRIES = 3
TOP_LOGPROBS = 20  # vLLM's default ceiling


def null_backend(items: Sequence[Item]) -> list[str]:
    return ["" for _ in items]


def regex_backend(items: Sequence[Item]) -> list[str]:
    return [HOLD if item.task == GUARD and has_secret(item.context) else "" for item in items]


def qmk_backend(items: Sequence[Item]) -> list[str]:
    entries = qmk.dictionary()
    return [qmk.correct(last_word(item.context), entries) if item.task == FIX else "" for item in items]


def hold_probability(top: Sequence[dict]) -> float:
    """P(HOLD) / (P(HOLD) + P(SEND)) from the top log-probs of a reply's first token: a token counts for a word it
    begins, so a tokenizer that splits HOLD still counts; 0.5 when neither word is among them."""
    hold = send = 0.0
    for entry in top:
        token = entry["token"].strip().upper()
        if token and HOLD.startswith(token):
            hold += math.exp(entry["logprob"])
        elif token and SEND.startswith(token):
            send += math.exp(entry["logprob"])
    return hold / (hold + send) if hold + send else 0.5


def openai_backend(
    base_url: str, model: str, seed: int, workers: int
) -> Callable[[Sequence[Item]], list[tuple[str, float | None]]]:
    """(reply, P(HOLD) on guard items, else None) from a chat server, greedy, one request per item."""

    def ask(item: Item) -> tuple[str, float | None]:
        body = {
            "model": model,
            "messages": messages(item.task, item.context),
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "seed": seed,
        }
        if item.task == GUARD:
            body |= {"logprobs": True, "top_logprobs": TOP_LOGPROBS}
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    choice = json.load(response)["choices"][0]
                reply = choice["message"]["content"] or ""
                if item.task != GUARD:
                    return reply, None
                tokens = [t for t in choice["logprobs"]["content"] if t["token"].strip()]
                return reply, hold_probability(tokens[0]["top_logprobs"]) if tokens else 0.5
            except OSError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def run(items: Sequence[Item]) -> list[tuple[str, float | None]]:
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(ask, items))

    return run


def macos_backend(items: Sequence[Item]) -> list[str]:
    """What macOS's own spell checker would do; written as replies so the same reader applies."""
    from AppKit import NSSpellChecker  # noqa: PLC0415  (macOS only; the rest of the benchmark runs anywhere)

    checker = NSSpellChecker.sharedSpellChecker()
    replies = []
    for item in items:
        if item.task == FIX:
            word = last_word(item.context)
            start = len(item.context.rstrip(" ")) - len(word)
            change = checker.correctionForWordRange_inString_language_inSpellDocumentWithTag_(
                (start, len(word)), item.context, "en", 0
            )
            replies.append(change or "")
        elif item.context.endswith(" "):
            replies.append("")
        else:
            partial = item.context.rsplit(" ", 1)[-1]
            start = len(item.context) - len(partial)
            found = checker.completionsForPartialWordRange_inString_language_inSpellDocumentWithTag_(
                (start, len(partial)), item.context, "en", 0
            )
            best = str(found[0]) if found else ""
            replies.append(best[len(partial) :] if best.lower().startswith(partial.lower()) else "")
    return replies


def write_predictions(
    items: Sequence[Item], replies: Sequence[str], scores: Sequence[float | None], out: Path
) -> None:
    """One row per item: its reply, what the keyboard would do with it, and P(HOLD) where the backend gave one."""
    with out.open("w") as f:
        for item, reply, p_hold in zip(items, replies, scores, strict=True):
            row = {
                "id": item.id,
                "task": item.task,
                "reply": reply,
                "output": read_reply(item.task, item.context, reply),
            }
            f.write(json.dumps(row if p_hold is None else row | {"p_hold": p_hold}) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--backend", choices=("null", "openai", "macos", "qmk", "regex"), required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="", help="served model name, for --backend openai")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    items = read_items(args.items)
    scores: list[float | None] = [None] * len(items)
    if args.backend == "openai":
        answered = openai_backend(args.base_url, args.model, args.seed, args.workers)(items)
        replies, scores = [reply for reply, _ in answered], [p_hold for _, p_hold in answered]
    elif args.backend == "macos":
        replies = macos_backend(items)
    elif args.backend == "qmk":
        replies = qmk_backend(items)
    elif args.backend == "regex":
        replies = regex_backend(items)
    else:
        replies = null_backend(items)
    write_predictions(items, replies, scores, args.out)
    sys.stdout.write(f"{len(items)} predictions ({args.backend}) -> {args.out}\n")


if __name__ == "__main__":
    main()
