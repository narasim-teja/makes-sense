"""The White Circle step on Modal, apart from the main app so the rest runs without its secret.

    modal run -m makes_sense.modal_whitecircle::policies --environment-id <id>               # dry run
    modal run -m makes_sense.modal_whitecircle::policies --environment-id <id> --no-dry-run  # create them
    modal run -m makes_sense.modal_whitecircle::wc_score              # the term in configs/whitecircle-term.yaml

Run with `-m` from the repository's root, so `makes_sense` imports as a package.

Needs the Modal secret `whitecircle-secret` (WHITECIRCLE_API_KEY), and the images and volume of modal_app.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

from makes_sense.modal_app import CODE, WORK, _run, halo_image, secrets, volume

ROOT = "/mnt/halo"
app = modal.App("makes-sense-whitecircle")
wc_secrets = [*secrets, modal.Secret.from_name("whitecircle-secret")]


@app.function(image=halo_image, secrets=wc_secrets, timeout=10 * 60)
def policies(environment_id: str, dry_run: bool = True) -> None:
    """Create the keyboard's policies (configs/whitecircle-policies.json) with Halo's tool; a dry run first."""
    _run(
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
def wc_score() -> None:
    """Add the White Circle term to the completion groups; the other groups keep their keystroke rewards."""
    train = Path(WORK, "train")
    rows = [json.loads(line) for line in (train / "grpo.jsonl").read_text().splitlines() if line.strip()]
    (train / "grpo-complete.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["task"] == "complete"))
    config = Path(CODE, "makes_sense/configs/whitecircle-term.yaml")
    try:
        _run(
            "halo",
            "run",
            "score-offline-grpo",
            str(config),
            "--input",
            str(train / "grpo-complete.jsonl"),
            "--output",
            str(train / "grpo-complete-wc.jsonl"),
            cwd="/workspace",
        )
        _run(
            "python",
            "-m",
            "makes_sense.rl.combine",
            "--scored",
            str(train / "grpo-complete-wc.jsonl"),
            "--out",
            str(train / "grpo-complete-final.jsonl"),
        )
        others = "".join(json.dumps(r) + "\n" for r in rows if r["task"] != "complete")
        (train / "grpo-final.jsonl").write_text((train / "grpo-complete-final.jsonl").read_text() + others)
    finally:
        volume.commit()
