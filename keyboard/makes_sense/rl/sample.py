"""Sample the SFT teacher's answers to the RL prompts and write offline GRPO groups.

    python -m makes_sense.rl.sample --prompts train/rl-prompts.jsonl --base-url http://localhost:8000/v1 \
        --model m --out train/grpo.jsonl

Each RL prompt gets SAMPLES answers at temperature 1 through the same chat messages the benchmark sends. A group
is one row {prompt, completions, rewards, keys_rewards, task, kind}: `rewards` and `keys_rewards` both start as the
keystroke rewards (rewards.py); a later White Circle term rewrites `rewards` and `keys_rewards` keeps ours. A
group whose answers all earn the same reward has no advantage to learn from and is dropped, unless its task is in
--keep-tied: such a group adds only the pull back toward the sampled model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from makes_sense.rl.rewards import reward
from makes_sense.tasks import messages

SAMPLES = 8
MAX_TOKENS = 24
RETRIES = 3


def answers(base_url: str, model: str, prompt: dict, seed: int) -> list[str]:
    body = {
        "model": model,
        "messages": messages(prompt["task"], prompt["context"]),
        "n": SAMPLES,
        "temperature": 1.0,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return [c["message"]["content"] or "" for c in json.load(response)["choices"]]
        except OSError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--keep-tied", default="", help="comma-separated tasks whose tied groups are kept")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    keep_tied = set(filter(None, args.keep_tied.split(",")))

    prompts = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()]
    with ThreadPoolExecutor(args.workers) as pool:
        drawn = list(
            pool.map(lambda ip: answers(args.base_url, args.model, ip[1], args.seed + ip[0]), enumerate(prompts))
        )
    kept, tied = Counter(), Counter()
    with args.out.open("w") as out:
        for prompt, replies in zip(prompts, drawn, strict=True):
            rewards = [reward(prompt, reply) for reply in replies]
            if len(set(rewards)) == 1:
                tied[prompt["task"]] += 1
                if prompt["task"] not in keep_tied:
                    continue
            kept[prompt["task"]] += 1
            row = {
                "prompt": messages(prompt["task"], prompt["context"]),
                "completions": [[{"role": "assistant", "content": reply}] for reply in replies],
                "rewards": rewards,
                "keys_rewards": rewards,
                "task": prompt["task"],
                "kind": prompt.get("kind", ""),
            }
            out.write(json.dumps(row) + "\n")
    sys.stdout.write(json.dumps({"groups_written": dict(kept), "groups_tied": dict(tied)}) + "\n")


if __name__ == "__main__":
    main()
