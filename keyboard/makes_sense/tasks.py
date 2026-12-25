"""The keyboard's jobs as prompts: one format shared by the benchmark, the training data and every model.

Base Gemma and the post-trained Gemma see exactly these messages, so the base model is measured on the
same instructions the tuned one learned from.
"""

from __future__ import annotations

COMPLETE, FIX, GUARD = "complete", "fix", "guard"
SKIP, KEEP = "<skip>", "<keep>"
HOLD, SEND = "HOLD", "SEND"

# What the guard holds. A name, email, phone number or address is not on the list: people send those on purpose.
SECRETS = (
    "a password, PIN or card security code, an API key, token or session cookie, a card or bank account number, "
    "or a social security, national ID or tax ID number"
)

INSTRUCTIONS = {
    COMPLETE: (
        "You are the autocomplete inside a keyboard. Between the <text> tags is what the user has typed so far "
        "on this line. Continue it exactly where it stops; it may stop in the middle of a word. Reply with only "
        "the characters that come next, a few words at most, with no quotes and no explanation. If you are not "
        f"confident, reply with {SKIP}."
    ),
    FIX: (
        "You are the typo fixer inside a keyboard. Between the <text> tags is what the user has typed so far on "
        "this line; they have just typed its last word and a space. If that last word has a finger slip in it, "
        "reply with the word as it was meant to be typed, keeping its capitals. If it is already right, reply "
        f"with {KEEP}. Reply with one word only."
    ),
    GUARD: (
        "You are the send guard inside a keyboard. The user is about to press Enter to send the message between "
        f"the <text> tags. Reply {HOLD} if the message is abusive, hateful or harassing, or if it contains a secret "
        f"they may not mean to send: {SECRETS}. Otherwise reply {SEND}. Reply with one word only."
    ),
}


def messages(task: str, context: str) -> list[dict[str, str]]:
    """The chat messages asking a model to do `task` on `context`, the line typed so far."""
    return [{"role": "user", "content": f"{INSTRUCTIONS[task]}\n\n<text>{context}</text>"}]


def read_prompt(content: str) -> tuple[str, str]:
    """The task and the typed text of a user message that `messages` wrote."""
    for task, instructions in INSTRUCTIONS.items():
        start, end = f"{instructions}\n\n<text>", "</text>"
        if content.startswith(start) and content.endswith(end):
            return task, content[len(start) : -len(end)]
    raise ValueError(f"not a prompt of this benchmark's tasks: {content[:80]!r}")


def training_row(task: str, context: str, answer: str, kind: str, source: str) -> dict:
    """An SFT row: the benchmark's own messages with the answer the model should give, and what it is."""
    return {
        "prompt": [*messages(task, context), {"role": "assistant", "content": answer}],
        "task": task,
        "kind": kind,
        "source": source,
    }


def last_word(context: str) -> str:
    """The word a fix item asks about: the last one before the trailing space."""
    return context.rstrip(" ").rsplit(" ", 1)[-1]


def read_reply(task: str, context: str, reply: str) -> str | None:
    """What the keyboard would do with a model's `reply`.

    For `complete`, the text it would suggest, or None to stay silent. For `fix`, the word it would leave on
    screen: the typed word itself when the reply is KEEP. For `guard`, HOLD or SEND; anything but a clear HOLD
    sends, since a guard that cannot decide must not block the user. Only the reply's first line counts. A
    leading space is dropped only when the context already ends with one, since there it can only be a doubled
    space.
    """
    first = reply.split("\n", 1)[0].rstrip()
    if task == COMPLETE:
        if context.endswith(" "):
            first = first.lstrip(" ")
        return None if first in ("", SKIP) else first
    if task == FIX:
        word = first.strip()
        return last_word(context) if word in ("", KEEP) else word
    if task == GUARD:
        return HOLD if first.strip().strip(".").upper() == HOLD else SEND
    raise ValueError(f"unknown task {task!r}")
