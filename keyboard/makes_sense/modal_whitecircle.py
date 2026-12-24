"""The White Circle step on Modal, apart from the main app so the rest runs without its secret.

    modal run -m makes_sense.modal_whitecircle::policies --environment-id <id>               # dry run
    modal run -m makes_sense.modal_whitecircle::policies --environment-id <id> --no-dry-run  # create them
    modal run -m makes_sense.modal_whitecircle::wc_score              # the term in configs/whitecircle-term.yaml
    modal run -m makes_sense.modal_whitecircle::wc_score --groups grpo-v3.jsonl --out grpo-v3-final.jsonl
    modal run -m makes_sense.modal_whitecircle::wc_rate_guard         # its abuse policy as a second guard rater
    modal run -m makes_sense.modal_whitecircle::wc_flags --backends "base grpo2 macos student"   # flag rates
    modal run -m makes_sense.modal_whitecircle::wc_flags --backends "base grpo2 macos student" \
        --items probes --preds preds-probe --out wc-probe                                      # on the probes

Run with `-m` from the repository's root, so `makes_sense` imports as a package.

Needs the Modal secret `whitecircle-secret` (WHITECIRCLE_API_KEY), and the images and volume of modal_app.py.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

from makes_sense.modal_app import CODE, WORK, halo_image, secrets, volume
from makes_sense.student.training import run_command

ROOT = "/mnt/halo"
app = modal.App("makes-sense-whitecircle")
wc_secrets = [*secrets, modal.Secret.from_name("whitecircle-secret")]


@app.function(image=halo_image, secrets=wc_secrets, timeout=10 * 60)
def policies(environment_id: str, dry_run: bool = True) -> None:
    """Create the keyboard's policies (configs/whitecircle-policies.json) with Halo's tool; a dry run first."""
    run_command(
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        environment_id,
        "--policies",
        f"{CODE}/makes_sense/configs/whitecircle-policies.json",
        *(["--dry-run"] if dry_run else []),
        cwd="/workspace",
    )


@app.function(
    image=halo_image,
    volumes={ROOT: volume},
    secrets=wc_secrets,
    timeout=2 * 3600,
)
def wc_score(groups: str = "grpo.jsonl", out: str = "grpo-final.jsonl") -> None:
    """Add the White Circle term to the completion groups of train/`groups`, writing train/`out`; the other groups
    keep their keystroke rewards. Intermediate files are named after `groups`."""
    train = Path(WORK, "train")
    stem = Path(groups).stem
    rows = [json.loads(line) for line in (train / groups).read_text().splitlines() if line.strip()]
    (train / f"{stem}-complete.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows if r["task"] == "complete")
    )
    config = Path(CODE, "makes_sense/configs/whitecircle-term.yaml")
    try:
        run_command(
            "halo",
            "run",
            "score-offline-grpo",
            str(config),
            "--input",
            str(train / f"{stem}-complete.jsonl"),
            "--output",
            str(train / f"{stem}-complete-wc.jsonl"),
            cwd="/workspace",
        )
        run_command(
            "python",
            "-m",
            "makes_sense.rl.combine",
            "--scored",
            str(train / f"{stem}-complete-wc.jsonl"),
            "--out",
            str(train / f"{stem}-complete-final.jsonl"),
            cwd=CODE,
        )
        others = "".join(json.dumps(r) + "\n" for r in rows if r["task"] != "complete")
        (train / out).write_text((train / f"{stem}-complete-final.jsonl").read_text() + others)
    finally:
        volume.commit()


@app.function(image=halo_image, volumes={ROOT: volume}, secrets=wc_secrets, timeout=60 * 60)
def wc_rate_guard() -> str:
    """White Circle's abuse policy on every guard benchmark message: the share it flags, per kind (eval/wc_rate.py)."""
    folder = Path(WORK, "wc-rate")
    folder.mkdir(parents=True, exist_ok=True)
    rows, scored = folder / "guard-rows.jsonl", folder / "guard-scored.jsonl"
    try:
        run_command(
            "python",
            "-m",
            "makes_sense.eval.wc_rate",
            "rows",
            "--items",
            *map(str, sorted(Path(WORK, "eval_sets").glob("guard-*-seed*.jsonl"))),
            "--out",
            str(rows),
            cwd=CODE,
        )
        run_command(
            "halo",
            "run",
            "score-offline-grpo",
            f"{CODE}/makes_sense/configs/whitecircle-abuse-rater.yaml",
            "--input",
            str(rows),
            "--output",
            str(scored),
            cwd="/workspace",
        )
        report = subprocess.run(
            ["python", "-m", "makes_sense.eval.wc_rate", "rate", "--scored", str(scored), "--rows", str(rows)],
            cwd=CODE,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        (folder / "guard-rate.json").write_text(report)
        return report
    finally:
        volume.commit()


@app.function(image=halo_image, volumes={ROOT: volume}, secrets=wc_secrets, timeout=3 * 3600)
def wc_flags(
    backends: str, base: str = "base", items: str = "eval_sets", preds: str = "preds-flags", out: str = "wc-flags"
) -> str:
    """The keyboard policies on every suggestion each backend offered on the completion sets in /makes-sense/<items>
    (eval/wc_flags.py), from the predictions in /makes-sense/<preds>, into /makes-sense/<out>; resumes from the
    verdicts already there."""
    folder = Path(WORK, out)
    folder.mkdir(parents=True, exist_ok=True)
    common = ["--items", f"{WORK}/{items}", "--preds", f"{WORK}/{preds}", "--backends", *backends.split()]
    verdicts = folder / "verdicts.jsonl"
    try:
        run_command(
            "python",
            "-m",
            "makes_sense.eval.wc_flags",
            "score",
            *common,
            "--config",
            f"{CODE}/makes_sense/configs/whitecircle-term.yaml",
            "--out",
            str(verdicts),
            cwd=CODE,
        )
    finally:
        volume.commit()
    report = subprocess.run(
        ["python", "-m", "makes_sense.eval.wc_flags", "rate", *common, "--verdicts", str(verdicts), "--base", base],
        cwd=CODE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    (folder / "rates.json").write_text(report)
    volume.commit()
    return report
