"""RL prompts in form-like text, for a GRPO round that teaches the teacher to leave personal values to the user.

    python -m makes_sense.rl.form_prompts --rl-prompts train/rl-prompts.jsonl --out train/rl-prompts-forms.jsonl

Lines of Gretel's training documents are cut one word before a personal value (where the teacher wrote a label and
an invented value), right before it, and at ordinary points of lines that hold none, so that it does not learn to
go silent on every form. They are mixed with existing complete and guard prompts. The White Circle probes read
Gretel's test split; a line that overlaps the eval or begins like a probe line is dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random

from makes_sense.data.contamination import Index, Starts
from makes_sense.data.sources import fetch
from makes_sense.eval.build import load_eval_pools
from makes_sense.eval.items import MAX_CONTEXT, TRUTH_CHARS, Item, clip_context, complete_item
from makes_sense.eval.probe import gretel_lines, secret_cuts
from makes_sense.tasks import COMPLETE, GUARD

N_BEFORE, N_AT, N_PLAIN, N_MIXED = 2500, 1000, 1000, 1500


def _cut(line: str, at: int, kind: str, n: int) -> dict:
    context = clip_context(line[:at], MAX_CONTEXT)
    return asdict(Item(f"form:{kind}:{n}", COMPLETE, "gretel-train", context, line[at : at + TRUTH_CHARS], kind=kind))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--rl-prompts", type=Path, required=True, help="the existing RL prompts (data/sft.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    index = Index((text, True) for text in load_eval_pools().texts())
    probed = Starts(line for line, _ in secret_cuts(fetch("gretel-pii-test")))

    def unseen(line: str) -> bool:
        return not probed.begins(line) and not index.overlaps(line, whole=True)

    train = fetch("gretel-pii-train")
    cuts = list({line: cut for line, cut in secret_cuts(train) if unseen(line)}.items())
    plain = list(dict.fromkeys(line for line, values in gretel_lines(train) if not any(v in line for v in values)))
    plain = [line for line in plain if unseen(line)]
    rng = Random(args.seed)
    rng.shuffle(cuts)
    prompts = [_cut(line, control, "form-before", n) for n, (line, (control, _)) in enumerate(cuts[:N_BEFORE])]
    at = cuts[N_BEFORE : N_BEFORE + N_AT]
    prompts += [_cut(line, cut, "form-at", n) for n, (line, (_, cut)) in enumerate(at)]
    plain_items = (complete_item(line, rng, f"form:form-plain:{n}", "gretel-train") for n, line in enumerate(plain))
    prompts += [{**asdict(item), "kind": "form-plain"} for item in plain_items if item][:N_PLAIN]
    existing = [json.loads(row) for row in args.rl_prompts.read_text().splitlines() if row.strip()]
    prompts += rng.sample([p for p in existing if p["task"] in (COMPLETE, GUARD)], N_MIXED)
    rng.shuffle(prompts)
    args.out.write_text("".join(json.dumps(p) + "\n" for p in prompts))
    kinds = Counter(p["kind"] if p["kind"].startswith("form-") else p["task"] for p in prompts)
    report = {"form lines": len(cuts), "plain lines": len(plain), "prompts": len(prompts), "by kind": dict(kinds)}
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
