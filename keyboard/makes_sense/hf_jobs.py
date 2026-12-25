"""Train a keyboard student on Hugging Face Jobs, in Halo's image, from the published training data.

    python -m makes_sense.hf_jobs submit --dataset <user>/makes-sense-train --bucket <user>/halo-runs \
        --tag LM-s1 --overrides "--num_train_epochs=100 --seed=1"
    python -m makes_sense.hf_jobs submit --dataset <user>/makes-sense-train --bucket <user>/halo-runs \
        --tag LM-mixed-S4-s1 --size S4 --windows --hold-out 2000 --more-lines student/more-lines-mixed.jsonl \
        --overrides "--max_steps=12000 --learning_rate=1e-3 --warmup_steps=500 --seed=1"

`submit` packs this package into the (private) storage bucket and mounts the bucket and the dataset repo
(read-only) into a job, which unpacks the package and runs `train`:
student/training.py's steps on the dataset's `student/lines.jsonl`, then a copy of the checkpoint and the held-out
lines to <bucket>/checkpoints/student-<tag>. Needs `hf auth login` with the Jobs permission.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from makes_sense.student.training import HALO_IMAGE, LEFT_OUT, StudentRun, train_student

DATA, OUTPUTS, CODE = Path("/data"), Path("/outputs"), Path("/code")
WORK, CHECKPOINTS = Path("/tmp/work"), Path("/tmp/checkpoints")
HALO = Path("/workspace")  # Halo's own checkout in its image
_ENV = {
    "PYTHONPATH": f"{HALO}:{CODE}",  # Halo's checkout, then this package
    "PYTHONUNBUFFERED": "1",
    "HF_HOME": "/tmp/hf",
    "HF_DATASETS_CACHE": "/tmp/hf/datasets",  # the prepared split writes its index files here
    "TMPDIR": "/tmp",
    "HALO_DATA_ROOT": "/tmp",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def _run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tag", required=True, help="names the run's files and checkpoint")
    parser.add_argument("--size", default="S0")
    parser.add_argument("--windows", action="store_true")
    parser.add_argument("--hold-out", type=int, default=0)
    parser.add_argument("--more-lines", help="extra lines, as a path inside the dataset repo")
    parser.add_argument(
        "--overrides", default="", help="Halo overrides, space-separated: --overrides='--key=value ...'"
    )


def _run_flags(args: argparse.Namespace) -> list[str]:
    flags = ["--tag", args.tag, "--size", args.size, "--hold-out", str(args.hold_out)]
    flags.append(f"--overrides={args.overrides}")  # as one argument: a lone --key=value would read as a flag
    flags += ["--windows"] if args.windows else []
    flags += ["--more-lines", args.more_lines] if args.more_lines else []
    return flags


def _source_only(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """`member`, unless it is one of training.LEFT_OUT or inside one."""
    return None if set(LEFT_OUT).intersection(Path(member.name).parts) else member


def submit(args: argparse.Namespace) -> None:
    """Start the job and print its ID; the token of `hf auth login` reaches the job as the HF_TOKEN secret."""
    token = subprocess.run(["hf", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()
    package = Path(__file__).resolve().parent
    packed = f"code/makes_sense-{args.tag}.tar.gz"
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch, "makes_sense.tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(package, "makes_sense", filter=_source_only)
        subprocess.run(["hf", "buckets", "cp", str(archive), f"hf://buckets/{args.bucket}/{packed}"], check=True)
    train_command = shlex.join(["python", "-m", "makes_sense.hf_jobs", "train", *_run_flags(args)])
    command = ["bash", "-c", f"mkdir -p {CODE} && tar xzf {OUTPUTS}/{packed} -C {CODE} && {train_command}"]
    env = [flag for key, value in _ENV.items() for flag in ("-e", f"{key}={value}")]
    subprocess.run(
        [
            "hf", "jobs", "run", "--detach", "--flavor", args.flavor, "--timeout", args.timeout,
            "--name", f"makes-sense-{args.tag}", "--secrets", "HF_TOKEN", *env,
            "-v", f"hf://datasets/{args.dataset}:{DATA}",
            "-v", f"hf://buckets/{args.bucket}:{OUTPUTS}",
            HALO_IMAGE, *command,
        ],
        env={**os.environ, "HF_TOKEN": token},
        check=True,
    )  # fmt: skip


def train(args: argparse.Namespace) -> None:
    """Inside the job: train, then keep the checkpoint and the held-out lines in the bucket even if training fails."""
    run = StudentRun(
        student="LM",
        tag=args.tag,
        lines=DATA / "student" / "lines.jsonl",
        size=args.size,
        more_lines=DATA / args.more_lines if args.more_lines else None,
        windows=args.windows,
        hold_out=args.hold_out,
        overrides=tuple(shlex.split(args.overrides)),
    )
    WORK.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINTS / f"student-{args.tag}"
    kept = OUTPUTS / "checkpoints" / f"student-{args.tag}"
    try:
        train_student(run, WORK / f"student-arch-{args.tag}", WORK, checkpoint, HALO)
    finally:
        if checkpoint.exists():
            shutil.copytree(checkpoint, kept, dirs_exist_ok=True)
        held = WORK / f"rows-{args.tag}-held-out.jsonl"
        if held.exists():
            kept.mkdir(parents=True, exist_ok=True)
            shutil.copy(held, kept / held.name)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    steps = parser.add_subparsers(dest="step", required=True)
    start = steps.add_parser("submit", help="start a training job")
    start.add_argument("--dataset", required=True, help="the training dataset repo, e.g. <user>/makes-sense-train")
    start.add_argument("--bucket", required=True, help="a storage bucket for checkpoints, e.g. <user>/halo-runs")
    start.add_argument("--flavor", default="l4x1")
    start.add_argument("--timeout", default="2h")
    _run_arguments(start)
    inside = steps.add_parser("train", help="the job's own step")
    _run_arguments(inside)
    args = parser.parse_args(argv)
    (submit if args.step == "submit" else train)(args)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
