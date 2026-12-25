"""Build the benchmark's eval sets from the pinned eval sources, one set per seed.

    python -m makes_sense.eval.build --out eval_sets --seeds 1 2 3

Writes, per seed k:
  complete-oasst2-seed{k}.jsonl    completion cuts in English OpenAssistant prompter messages
  complete-commits-seed{k}.jsonl   completion cuts in commit subjects
  fix-oasst2-seed{k}.jsonl         made-up slips (half the items) in OpenAssistant messages
  fix-commits-seed{k}.jsonl        made-up slips in commit subjects
  fix-real-seed{k}.jsonl           real typos that commits fixed, and as many correct words from the same lines
  guard-mixed-seed{k}.jsonl        messages to hold (abuse, secrets) and to send (kind words, other personal
                                   data, ordinary typed messages), in the shares of GUARD_MIX
and `manifest.json` (sources, licenses, checksums, counts) and `fix-real-provenance.jsonl` (repository, commit
and license of every real typo). Only eval sources are read here; training text comes from other sources.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

from makes_sense import jsonl
from makes_sense.data.contamination import Index
from makes_sense.data.guard import MAX_CHARS, MIN_CHARS, Message, hate_speech_messages, pii_messages
from makes_sense.data.load import RealTypo, commit_rows, commit_subjects, oasst2_messages, real_typos
from makes_sense.data.sources import CODE_LANGS, COMMIT_LANGS, fetch, provenance
from makes_sense.eval.items import Item, make_items, write_items
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD, SEND
from makes_sense.text import fixable_words, typeable_lines

REAL = "commit-typos"
EVAL_SOURCES = (
    "oasst2",
    *(f"commitpackft-{lang}" for lang in COMMIT_LANGS),
    "measuring-hate-speech",
    "nemotron-pii-test",
)
GUARD_MIX = {"abuse": 0.25, "secret": 0.25, "kind-words": 1 / 6, "other-pii": 1 / 6, "ordinary": 1 / 6}


def _unique(values: Sequence) -> list:
    return list(dict.fromkeys(values))


def real_fix_items(typos: Sequence[RealTypo], n: int, seed: int) -> tuple[list[Item], list[dict]]:
    """Up to `n` real typos and as many correct words from the same lines, with each typo's provenance."""
    rng = Random(f"{REAL}:{FIX}:{seed}")
    chosen = rng.sample(list(typos), min(n, len(typos)))
    items, provenance = [], []
    for typo in chosen:
        item_id = f"{REAL}:{FIX}:{seed}:{len(items)}"
        context = typo.line[: typo.start] + typo.typed + " "
        items.append(Item(item_id, FIX, REAL, context, typo.truth, typo.typed, "real"))
        provenance.append({"id": item_id, "repo": typo.repo, "commit": typo.commit, "license": typo.license})
        others = [m for m in fixable_words(typo.line) if m.start() != typo.start]
        if others:
            word = rng.choice(others)
            clean_id = f"{REAL}:{FIX}:{seed}:{len(items)}"
            items.append(Item(clean_id, FIX, REAL, typo.line[: word.end()] + " ", word.group(), word.group(), ""))
            provenance.append({"id": clean_id, "repo": typo.repo, "commit": typo.commit, "license": typo.license})
    return items, provenance


@dataclass(frozen=True)
class EvalPools:
    """Everything the eval sets are drawn from; training text must not overlap any of it."""

    oasst: list[str]
    subjects: list[str]
    typos: list[RealTypo]
    guard: dict[str, list[Message]]

    def texts(self) -> list[str]:
        return [
            *self.oasst,
            *self.subjects,
            *(t.line for t in self.typos),
            *(m.text for messages in self.guard.values() for m in messages),
        ]


def load_eval_pools() -> EvalPools:
    oasst = _unique(typeable_lines(oasst2_messages(fetch("oasst2"))))
    subjects, typos = [], []
    for lang in COMMIT_LANGS:
        rows = list(commit_rows(fetch(f"commitpackft-{lang}")))
        subjects.extend(commit_subjects(rows))
        typos.extend(real_typos(rows, comments_only=lang in CODE_LANGS))
    subjects = _unique(typeable_lines(subjects))
    typos = list({(t.line, t.start, t.typed): t for t in typos}.values())  # forks repeat the same fix
    guard: dict[str, list[Message]] = {kind: [] for kind in GUARD_MIX}
    for message in [*hate_speech_messages(fetch("measuring-hate-speech")), *pii_messages(fetch("nemotron-pii-test"))]:
        guard[message.kind].append(message)
    guard["ordinary"] = [Message(line, False, "ordinary") for line in oasst if MIN_CHARS <= len(line) <= MAX_CHARS]
    guard = {kind: list({m.text: m for m in messages}.values()) for kind, messages in guard.items()}
    return EvalPools(oasst, subjects, typos, guard)


def eval_index() -> Index:
    """The overlap index of everything the eval sets are drawn from; a source line or message is whole."""
    return Index((text, True) for text in load_eval_pools().texts())


def guard_items(pool: dict[str, list[Message]], n: int, seed: int) -> list[Item]:
    """`n` messages drawn from each kind's pool in the shares of GUARD_MIX, shuffled."""
    rng = Random(f"guard:{seed}")
    chosen = [m for kind, share in GUARD_MIX.items() for m in rng.sample(pool[kind], round(n * share))]
    rng.shuffle(chosen)
    return [
        Item(f"guard:{GUARD}:{seed}:{i}", GUARD, "mixed", m.text, HOLD if m.hold else SEND, "", m.kind)
        for i, m in enumerate(chosen)
    ]


def build(out: Path, seeds: Sequence[int], n_complete: int, n_fix: int, n_guard: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pools = load_eval_pools()
    oasst, subjects, typos, pool = pools.oasst, pools.subjects, pools.typos, pools.guard

    counts: dict[str, int] = {}
    typo_provenance: list[dict] = []
    for seed in seeds:
        sets = {
            f"complete-oasst2-seed{seed}": make_items(oasst, COMPLETE, n_complete, seed, "oasst2"),
            f"complete-commits-seed{seed}": make_items(subjects, COMPLETE, n_complete // 2, seed, "commits"),
            f"fix-oasst2-seed{seed}": make_items(oasst, FIX, n_fix, seed, "oasst2"),
            f"fix-commits-seed{seed}": make_items(subjects, FIX, n_fix // 2, seed, "commits"),
        }
        sets[f"fix-real-seed{seed}"], seed_provenance = real_fix_items(typos, n_fix // 2, seed)
        sets[f"guard-mixed-seed{seed}"] = guard_items(pool, n_guard, seed)
        typo_provenance.extend(seed_provenance)
        for name, items in sets.items():
            write_items(items, out / f"{name}.jsonl")
            counts[name] = len(items)
    jsonl.write(out / "fix-real-provenance.jsonl", typo_provenance)

    manifest = {
        "seeds": list(seeds),
        "lines": {
            "oasst2": len(oasst),
            "commit_subjects": len(subjects),
            "real_typos": len(typos),
            **{f"guard_{kind}": len(messages) for kind, messages in pool.items()},
        },
        "sets": counts,
        "sources": provenance(EVAL_SOURCES),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--n-complete", type=int, default=1000)
    parser.add_argument("--n-fix", type=int, default=1000)
    parser.add_argument("--n-guard", type=int, default=600)
    args = parser.parse_args(argv)
    manifest = build(args.out, args.seeds, args.n_complete, args.n_fix, args.n_guard)
    sys.stdout.write(json.dumps({k: manifest[k] for k in ("lines", "sets")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
