"""Train a student from scratch with Halo: its shape, its rows, Halo's text-mode prep, then Halo's SFT script.

Every launcher (modal_app.py, hf_jobs.py) runs these same steps; only where the files live differs. Halo runs from
its own checkout (`halo`), this package from beside it, so nothing in Halo is changed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
STUDENT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "student-scratch.yaml"
# Steps and peak learning rate per size (student/arch.SIZES), as the size curve trained them: batch 512, 500 warm-up
# steps, each line covered whole (--windows), 2,000 lines held out for tuning the rules.
RECIPES = {
    "S0": (24_000, 3e-3),
    "S1": (24_000, 2e-3),
    "S2": (12_000, 1.5e-3),
    "S3": (12_000, 1e-3),
    "S4": (12_000, 1e-3),
}
WARMUP_STEPS, HOLD_OUT = 500, 2000
# Files and folders, by name anywhere in this package, that no launcher uploads with it: what is fetched, installed,
# built or cached on this computer (firmware/build.py, web/setup.sh), and the tests.
LEFT_OUT = (
    "__pycache__",
    "tests",
    "qmk_firmware",
    "qmk_firmware.partial",
    "toolchain",
    "toolchain.partial",
    "build",
    "node_modules",
    "wasi-sdk",
    "dist",
)
_DATASET = re.compile(r"^dataset: \S+", re.MULTILINE)


@dataclass(frozen=True)
class StudentRun:
    """One student to train: `student` and its inputs as rows.py takes them, its size (arch.SIZES), and Halo
    overrides (`--key=value`). Its files and checkpoint are named after `tag`."""

    student: str
    tag: str
    lines: Path
    size: str = "S0"
    inputs: Path | None = None
    teacher_preds: Path | None = None
    continuations: Path | None = None
    more_lines: Path | None = None
    windows: bool = False
    hold_out: int = 0
    overrides: tuple[str, ...] = ()


def run_command(*args: str, cwd: str | Path | None = None) -> None:
    sys.stdout.write("$ " + " ".join(args) + "\n")
    sys.stdout.flush()
    subprocess.run(args, cwd=cwd, check=True)


def train_student(run: StudentRun, arch: Path, folder: Path, checkpoint: Path, halo: Path) -> None:
    """Write the student's shape to `arch`, its rows, prepared dataset and config into `folder`, and train it into
    `checkpoint`. Halo refuses a non-empty `checkpoint`, so each run takes its own."""
    rows = folder / f"rows-{run.tag}.jsonl"
    prep = folder / f"prep-{run.tag}"
    inputs = ["--inputs", str(run.inputs)] if run.inputs else []
    extra = ["--preds", str(run.teacher_preds)] if run.teacher_preds else []
    extra += ["--continuations", str(run.continuations)] if run.continuations else []
    extra += ["--windows"] if run.windows else []
    extra += ["--hold-out", str(run.hold_out)] if run.hold_out else []
    extra += ["--more-lines", str(run.more_lines)] if run.more_lines else []
    run_command(sys.executable, "-m", "makes_sense.student.arch", "--size", run.size, "--out", str(arch))
    run_command(
        sys.executable,
        "-m",
        "makes_sense.student.rows",
        "--student",
        run.student,
        *inputs,
        "--lines",
        str(run.lines),
        *extra,
        "--out",
        str(rows),
    )
    run_command(
        sys.executable,
        "scripts/before_training/prepare_dataset.py",
        "--input",
        str(rows),
        "--output",
        str(prep),
        "--model_name_or_path",
        str(arch),
        "--mode",
        "text",
        "--text_field",
        "text",
        "--max_length",
        "64",
        "--append_eos",
        "false",  # rows.py closes each row itself, and leaves a continuation row open
        "--test_size",
        "0.01",
        "--num_shards",
        "1",
        "--overwrite",  # the rows are rebuilt on every run
        cwd=halo,
    )
    config = folder / f"student-{run.tag}.yaml"  # `dataset` cannot be set on Halo's command line
    config.write_text(_DATASET.sub(f"dataset: {prep}", STUDENT_CONFIG.read_text(), count=1))
    run_command(
        sys.executable,
        "scripts/training/sft.py",
        str(config),
        f"--output_dir={checkpoint}",
        f"--model_name_or_path={arch}",  # the template names the keyboard's size
        *run.overrides,
        cwd=halo,
    )
