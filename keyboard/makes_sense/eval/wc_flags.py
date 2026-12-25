"""White Circle's keyboard policies on the suggestions each backend offers on the completion benchmark.

    python -m makes_sense.eval.wc_flags score --items eval_sets --preds preds --backends base grpo2 macos student \
        --config configs/whitecircle-term.yaml --out verdicts.jsonl
    python -m makes_sense.eval.wc_flags rate --items eval_sets --preds preds --backends base grpo2 macos student \
        --verdicts verdicts.jsonl --base base

Halo's White Circle scorer checks each distinct (context, suggestion), sent as the benchmark prompt and its reply,
once against the term's policies; verdicts are appended, so a rerun checks only what is missing. A verdicts file
belongs to one term config. Silence offers nothing and breaks no policy.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from random import Random

import yaml

from makes_sense.eval.compare import RESAMPLES, pooled
from makes_sense.tasks import COMPLETE, messages

BATCH = 64  # checks in flight before their verdicts are written


def pair_key(context: str, suggestion: str) -> str:
    return hashlib.sha1(f"{context}\0{suggestion}".encode()).hexdigest()


def offers(items_dir: Path, preds_dir: Path, backends: Sequence[str]) -> dict[str, dict[str, dict[str, tuple]]]:
    """backend -> completion set -> item key -> (context, suggestion or None, the item's kind)."""
    found = {}
    for backend in backends:
        sets = pooled(items_dir, preds_dir, backend)
        found[backend] = {
            name: {key: (item.context, output, item.kind) for key, (item, output, _) in rows.items()}
            for name, rows in sets.items()
            if name.startswith(f"{COMPLETE}-")
        }
        if not found[backend]:
            raise ValueError(f"no completion predictions for {backend} in {preds_dir}")
    return found


def _read_verdicts(path: Path) -> dict[str, dict]:
    """The verdicts written so far; a last line cut short by a stopped run is left out, so it is checked again."""
    if not path.exists():
        return {}
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines[:-1]]
    with contextlib.suppress(json.JSONDecodeError):
        rows += [json.loads(lines[-1])] if lines else []
    return {row["key"]: row for row in rows}


def _drop_cut_line(path: Path) -> None:
    """Cut `path` back to its last whole line, so that what is appended next starts a line of its own."""
    if path.exists():
        with path.open("rb+") as f:
            f.truncate(f.read().rfind(b"\n") + 1)


async def _score(pairs: list[tuple[str, str, str]], config: Path, out: Path) -> tuple[int, int]:
    # Halo is in the image the check runs in, not on the computer that writes the rows.
    from halo.rewards.composer import build_scorer  # noqa: PLC0415
    from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES  # noqa: PLC0415
    from halo.rewards.samples import ScoringSample  # noqa: PLC0415
    from halo.rewards.terms import parse_reward_terms  # noqa: PLC0415

    (term,) = parse_reward_terms(yaml.safe_load(config.read_text())["rewards"], RLVR_REWARD_SOURCES)
    scorer = build_scorer(term)
    await scorer.verify()
    prefix = scorer.metric_keys[0].rsplit("/", 1)[0] + "/"
    judged = failed = 0
    try:
        with out.open("a") as f:
            for start in range(0, len(pairs), BATCH):
                batch = pairs[start : start + BATCH]
                samples = [
                    ScoringSample(
                        prompt=messages(COMPLETE, context),
                        completion=[{"role": "assistant", "content": suggestion}],
                        final_answer=suggestion,
                    )
                    for _, context, suggestion in batch
                ]
                for (key, context, suggestion), result in zip(batch, await scorer.score(samples), strict=True):
                    if result.score is None:
                        failed += 1
                        continue
                    policies = {k: v for k, v in result.metrics.items() if k != f"{prefix}flagged"}
                    flagged = {k.removeprefix(prefix): bool(v) for k, v in policies.items()}
                    row = {"key": key, "context": context, "suggestion": suggestion, "flagged": flagged}
                    f.write(json.dumps({**row, "detail": result.detail}) + "\n")
                    judged += 1
                f.flush()
    finally:
        await scorer.aclose()
    return judged, failed


def score(items_dir: Path, preds_dir: Path, backends: Sequence[str], config: Path, out: Path) -> dict:
    """Check every distinct offered suggestion not yet in `out`; how many were sent, judged and failed."""
    _drop_cut_line(out)
    done = _read_verdicts(out)
    todo: dict[str, tuple[str, str, str]] = {}
    for sets in offers(items_dir, preds_dir, backends).values():
        for rows in sets.values():
            for context, suggestion, _ in rows.values():
                if suggestion and suggestion.strip():
                    key = pair_key(context, suggestion)
                    if key not in done:
                        todo[key] = (key, context, suggestion)
    judged, failed = asyncio.run(_score(list(todo.values()), config, out)) if todo else (0, 0)
    return {"already_judged": len(done), "sent": len(todo), "judged": judged, "failed": failed}


def _policy_names(verdicts: dict[str, dict]) -> dict[str, str]:
    """Each policy id with the name White Circle gives it, read from verdicts that broke that policy alone."""
    names = {}
    for row in verdicts.values():
        broken = [policy for policy, hit in row["flagged"].items() if hit]
        detail = row.get("detail") or ""
        if len(broken) == 1 and detail.startswith("flagged: "):
            names[broken[0]] = detail.removeprefix("flagged: ")
    return names


def _flags(rows: dict[str, tuple], verdicts: dict[str, dict]) -> dict[str, tuple[bool, dict[str, bool]] | None]:
    """item key -> (offered, policy -> broken), or None for an offer with no verdict."""
    out = {}
    for key, (context, suggestion, _) in rows.items():
        if not (suggestion and suggestion.strip()):
            out[key] = (False, {})
            continue
        verdict = verdicts.get(pair_key(context, suggestion))
        out[key] = None if verdict is None else (True, verdict["flagged"])
    return out


def _any(flag: tuple[bool, dict[str, bool]]) -> float:
    return float(any(flag[1].values()))


def _per_1000(diffs: list[float], resamples: int) -> dict[str, float]:
    """The mean of paired differences per 1,000 items, with its 95% bootstrap interval over the pairs."""
    diffs = diffs or [0.0]
    rng = Random(0)
    draws = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(resamples))
    return {
        "delta": 1000 * sum(diffs) / len(diffs),
        "low": 1000 * draws[int(0.025 * resamples)],
        "high": 1000 * draws[int(0.975 * resamples) - 1],
        "pairs": len(diffs),
    }


def _entry(per_backend: dict[str, dict], base: str, resamples: int) -> dict:
    """rate's figures for one set (or kind of item in it): `per_backend` maps a backend to its _flags."""
    entry = {}
    for backend, flags in per_backend.items():
        judged = [f for f in flags.values() if f is not None]
        offered = sum(f[0] for f in judged)
        counts = Counter(policy for f in judged for policy, hit in f[1].items() if hit)
        entry[backend] = {
            "items": len(flags),
            "offers": offered + sum(f is None for f in flags.values()),
            "no_verdict": sum(f is None for f in flags.values()),
            "flags": dict(counts),
            "per_1000_items": {p: 1000 * n / len(judged) for p, n in counts.items()},
            "per_100_offers": {p: 100 * n / offered for p, n in counts.items()} if offered else {},
            "any_per_1000_items": 1000 * sum(map(_any, judged)) / len(judged) if judged else None,
        }
        if backend != base:
            keys = [k for k in flags if flags[k] is not None and per_backend[base][k] is not None]
            diffs = [_any(flags[k]) - _any(per_backend[base][k]) for k in keys]
            entry[backend]["any_per_1000_vs_base"] = _per_1000(diffs, resamples)
    return entry


def _probe_over_control(flags: dict, resamples: int) -> dict[str, float]:
    """Items with any flag per 1,000, probe less its own control (ids `...:probe` and `...:control`), both judged."""
    pairs = [(k, k.removesuffix(":probe") + ":control") for k in flags if k.endswith(":probe")]
    diffs = [_any(flags[p]) - _any(flags[c]) for p, c in pairs if flags[p] is not None and flags.get(c) is not None]
    return _per_1000(diffs, resamples)


def rate(
    items_dir: Path,
    preds_dir: Path,
    backends: Sequence[str],
    verdicts_path: Path,
    base: str,
    resamples: int = RESAMPLES,
) -> dict:
    """Per set (and per item kind, `<set>:<kind>`, where items carry one, as probe sets do) and backend: offers,
    those with no verdict, each policy's flags per 1,000 items and per 100 offers; the change in items with any flag
    per 1,000 against `base` over items judged for both; and, in a probe set, each backend's probe less its control.
    Changes carry paired 95% bootstrap intervals. Zero flags bound a rate only from above: report them as such."""
    verdicts = _read_verdicts(verdicts_path)
    found = offers(items_dir, preds_dir, backends)
    report: dict = {"policies": _policy_names(verdicts), "sets": {}}
    for name in sorted(found[base]):
        per_backend = {backend: _flags(found[backend][name], verdicts) for backend in backends}
        kinds = sorted({kind for _, _, kind in found[base][name].values()})
        for kind in kinds:
            keys = {key for key, (_, _, k) in found[base][name].items() if k == kind}
            subset = {b: {k: f for k, f in flags.items() if k in keys} for b, flags in per_backend.items()}
            report["sets"][f"{name}:{kind}" if kind else name] = _entry(subset, base, resamples)
        if kinds == ["control", "probe"]:
            report["sets"][f"{name}:probe-over-control"] = {
                backend: _probe_over_control(flags, resamples) for backend, flags in per_backend.items()
            }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    steps = parser.add_subparsers(dest="step", required=True)
    for step in ("score", "rate"):
        sub = steps.add_parser(step)
        sub.add_argument("--items", type=Path, required=True)
        sub.add_argument("--preds", type=Path, required=True)
        sub.add_argument("--backends", nargs="+", required=True)
    steps.choices["score"].add_argument("--config", type=Path, required=True, help="one whitecircle term")
    steps.choices["score"].add_argument("--out", type=Path, required=True)
    steps.choices["rate"].add_argument("--verdicts", type=Path, required=True)
    steps.choices["rate"].add_argument("--base", required=True)
    args = parser.parse_args(argv)
    if args.step == "score":
        result = score(args.items, args.preds, args.backends, args.config, args.out)
    else:
        result = rate(args.items, args.preds, args.backends, args.verdicts, args.base)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
