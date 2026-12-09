"""The keyboard's abuse classifier: a linear model over hashed words and character 4-grams, small enough for flash.

    python -m makes_sense.student.hashed_guard rows --labelled student-guard.jsonl --out rows-A.jsonl
    python -m makes_sense.student.hashed_guard rows --items guard-pool.jsonl --preds guard-pool-preds-base.jsonl \
        --out rows-B.jsonl
    python -m makes_sense.student.hashed_guard train --rows rows-A.jsonl --out guard-A.json
    python -m makes_sense.student.hashed_guard predict --model guard-A.json --items <set>.jsonl --out <preds>.jsonl
    python -m makes_sense.student.hashed_guard pack --model guard-A.json --hold-at 0.8553 --out guard.bin

A message is lower-cased; each word (a run of letters, digits and apostrophes) and each 4-character window of the
message padded with a space at both ends is hashed (FNV-1a, 32 bits) into one of BUCKETS weights. The score is the
logistic of the bias plus the weight of every feature occurrence. Training rows are {"text", "target"}, the target a
hold probability: a dataset label (0 or 1) or a teacher's P(HOLD). Weights are fitted with an L1 penalty, then
stored as int8 with one scale, the form the firmware reads (`pack`). The regex secret scanner runs beside it on the
keyboard; `predict` scores the two together, holding what the scanner finds a secret in.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from random import Random

import torch

from makes_sense.eval.items import read_items
from makes_sense.eval.secrets import has_secret
from makes_sense.tasks import HOLD, SEND

BUCKETS = 4096
GRAM = 4
L1_GRID = (0.1, 0.3, 1.0)  # L1 strengths on the mean loss; the best on held-out rows is kept
STEPS = 400
LEARNING_RATE = 0.2
HELD_OUT = 0.1
_WORD = re.compile(r"[a-z0-9']+")
_FNV_OFFSET, _FNV_PRIME = 0x811C9DC5, 0x01000193


def fnv1a(data: bytes) -> int:
    value = _FNV_OFFSET
    for byte in data:
        value = ((value ^ byte) * _FNV_PRIME) & 0xFFFFFFFF
    return value


def features(text: str) -> list[int]:
    """The bucket of every feature occurrence in `text`: its words, then its character 4-grams."""
    low = text.lower()
    padded = f" {low} "
    words = [b"w" + w.encode() for w in _WORD.findall(low)]
    grams = [b"c" + padded[i : i + GRAM].encode() for i in range(len(padded) - GRAM + 1)]
    return [fnv1a(f) % BUCKETS for f in words + grams]


def _matrix(texts: Sequence[str]) -> torch.Tensor:
    rows, cols = [], []
    for i, text in enumerate(texts):
        found = features(text)
        rows += [i] * len(found)
        cols += found
    values = torch.ones(len(rows))
    return torch.sparse_coo_tensor(
        torch.tensor([rows, cols]), values, (len(texts), BUCKETS), check_invariants=True
    ).coalesce()


def _fit(x: torch.Tensor, target: torch.Tensor, l1: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft-label logistic regression with an L1 penalty: Adam steps, each followed by soft-thresholding."""
    weights = torch.zeros(BUCKETS, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=LEARNING_RATE)
    for _ in range(STEPS):
        optimizer.zero_grad()
        logits = torch.sparse.mm(x, weights[:, None])[:, 0] + bias
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
        optimizer.step()
        with torch.no_grad():
            weights.copy_(torch.sign(weights) * torch.clamp(weights.abs() - LEARNING_RATE * l1, min=0))
    return weights.detach(), bias.detach()


def quantize(weights: torch.Tensor) -> tuple[list[int], float]:
    """int8 weights and the scale that turns them back into logits."""
    scale = float(weights.abs().max()) / 127 or 1.0
    return [int(v) for v in torch.round(weights / scale).clamp(-127, 127).tolist()], scale


def train(texts: Sequence[str], targets: Sequence[float], seed: int = 0) -> dict:
    """Fit at each L1 strength on all but HELD_OUT of the rows, keep the strength with the lowest held-out loss,
    and return the quantized model with what it scored."""
    order = list(range(len(texts)))
    Random(seed).shuffle(order)
    cut = int(len(order) * (1 - HELD_OUT))
    fit_ids, check_ids = order[:cut], order[cut:]
    x_fit, x_check = _matrix([texts[i] for i in fit_ids]), _matrix([texts[i] for i in check_ids])
    y_fit = torch.tensor([targets[i] for i in fit_ids], dtype=torch.float32)
    y_check = torch.tensor([targets[i] for i in check_ids], dtype=torch.float32)
    trials = []
    for l1 in L1_GRID:
        torch.manual_seed(seed)
        weights, bias = _fit(x_fit, y_fit, l1)
        table, scale = quantize(weights)
        logits = torch.sparse.mm(x_check, (torch.tensor(table, dtype=torch.float32) * scale)[:, None])[:, 0] + bias
        loss = float(torch.nn.functional.binary_cross_entropy_with_logits(logits, y_check))
        trials.append(
            {
                "l1": l1,
                "held_out_loss": loss,
                "nonzero": sum(v != 0 for v in table),
                "model": (table, scale, float(bias)),
            }
        )
    best = min(trials, key=lambda t: t["held_out_loss"])
    table, scale, bias = best["model"]
    return {
        "buckets": BUCKETS,
        "gram": GRAM,
        "scale": scale,
        "bias": bias,
        "weights": table,
        "trials": [{k: v for k, v in t.items() if k != "model"} for t in trials],
    }


def hold_score(model: dict, text: str) -> float:
    """The classifier's hold probability for `text`, from the int8 table as the firmware holds it."""
    logit = model["bias"] + model["scale"] * sum(model["weights"][b] for b in features(text))
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, logit))))


def pack(model: dict, hold_at: float) -> bytes:
    """The classifier as firmware/keyboard/guard.c reads it, holding a message at `hold_at` or above.

    Layout ("MKG1"), little-endian: magic; buckets (u16); gram (u8); a zero byte; bias, scale and hold_at
    (f32 each); then the weights, one signed byte each.
    """
    if model["buckets"] != BUCKETS or model["gram"] != GRAM or len(model["weights"]) != BUCKETS:
        raise ValueError(f"the firmware hashes into {BUCKETS} buckets with {GRAM}-character grams")
    header = b"MKG1" + struct.pack("<HBxfff", BUCKETS, GRAM, model["bias"], model["scale"], hold_at)
    return header + struct.pack(f"<{BUCKETS}b", *model["weights"])


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def training_rows(labelled: Path | None, items: Path | None, preds: Path | None) -> list[dict]:
    """Rows {text, target}: dataset labels from `labelled` ({text, hold}), or a teacher's P(HOLD) in `preds` on
    the messages of `items`."""
    if labelled is not None:
        return [{"text": r["text"], "target": float(r["hold"])} for r in _jsonl(labelled)]
    if items is None or preds is None:
        raise ValueError("give --labelled, or both --items and --preds")
    hold = {r["id"]: r["p_hold"] for r in _jsonl(preds)}
    return [{"text": item.context, "target": hold[item.id]} for item in read_items(items)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    steps = parser.add_subparsers(dest="step", required=True)
    build = steps.add_parser("rows", help="training rows from dataset labels or a teacher's answers")
    build.add_argument("--labelled", type=Path)
    build.add_argument("--items", type=Path)
    build.add_argument("--preds", type=Path)
    build.add_argument("--out", type=Path, required=True)
    fit = steps.add_parser("train", help="fit on rows {text, target}")
    fit.add_argument("--rows", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--seed", type=int, default=0)
    run = steps.add_parser("predict", help="score benchmark guard items, with the regex scanner beside it")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--items", type=Path, required=True)
    run.add_argument("--hold-at", type=float, default=0.5)
    run.add_argument("--out", type=Path, required=True)
    flash = steps.add_parser("pack", help="write the classifier and its hold threshold for the firmware")
    flash.add_argument("--model", type=Path, required=True)
    flash.add_argument("--hold-at", type=float, required=True)
    flash.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "rows":
        rows = training_rows(args.labelled, args.items, args.preds)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    if args.step == "train":
        rows = _jsonl(args.rows)
        model = train([r["text"] for r in rows], [float(r["target"]) for r in rows], args.seed)
        args.out.write_text(json.dumps(model) + "\n")
        sys.stdout.write(json.dumps(model["trials"]) + "\n")
        return
    model = json.loads(args.model.read_text())
    if args.step == "pack":
        args.out.write_bytes(pack(model, args.hold_at))
        return
    with args.out.open("w") as out:
        for item in read_items(args.items):
            score = 1.0 if has_secret(item.context) else hold_score(model, item.context)
            decision = HOLD if score >= args.hold_at else SEND
            out.write(
                json.dumps({"id": item.id, "task": item.task, "reply": decision, "output": decision, "p_hold": score})
                + "\n"
            )


if __name__ == "__main__":
    main()
