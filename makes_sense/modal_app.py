"""Every GPU step of the keyboard teacher, on Modal: serve and score, label, train with Halo, merge.

    modal volume put halo-runs <local train dir> /makes-sense/train       # once per data build
    modal volume put halo-runs <local eval sets dir> /makes-sense/eval_sets
    modal run makes_sense/modal_app.py::score --model google/gemma-4-E2B-it --name base
    modal run makes_sense/modal_app.py::sft --config makes_sense/configs/teacher-sft1-e2b-lora.yaml    # pass 1
    modal run makes_sense/modal_app.py::merge --adapter /mnt/halo/checkpoints/teacher-sft1-e2b-lora
    modal run makes_sense/modal_app.py::label                     # pass 1's own samples decide <skip>
    modal run makes_sense/modal_app.py::sft --config makes_sense/configs/teacher-sft-e2b-lora.yaml     # pass 2
    modal run makes_sense/modal_app.py::merge --adapter /mnt/halo/checkpoints/teacher-sft-e2b-lora
    modal run makes_sense/modal_app.py::score --model /mnt/halo/checkpoints/teacher-sft-e2b-lora-merged --name sft
    modal run makes_sense/modal_app.py::score --model google/gemma-4-E2B-it --name base --sets 'guard-*'   # one task
    modal run makes_sense/modal_app.py::judge --model google/gemma-4-E2B-it --name base   # eval/run.py, no server
    modal run makes_sense/modal_app.py::grpo_sample
    modal run -m makes_sense.modal_whitecircle::wc_score   # or modal_app.py::keys_only
    modal run makes_sense/modal_app.py::grpo
    modal run makes_sense/modal_app.py::keep_tasks                 # v2: completion and guard groups only
    modal run makes_sense/modal_app.py::grpo --config makes_sense/configs/teacher-grpo2-e2b-lora.yaml
    modal run makes_sense/modal_app.py::merge --adapter /mnt/halo/checkpoints/teacher-grpo-e2b-lora
    modal run makes_sense/modal_app.py::score --model /mnt/halo/checkpoints/teacher-grpo-e2b-lora-merged --name grpo
    modal volume put halo-runs <local student dir> /makes-sense/student              # inputs.jsonl, lines.jsonl
    modal run makes_sense/modal_app.py::teach --model google/gemma-4-E2B-it --name base
    modal run makes_sense/modal_app.py::teach --model /mnt/halo/checkpoints/teacher-grpo-e2b-lora-merged --name tuned
    modal run makes_sense/modal_app.py::teach --model google/gemma-4-E2B-it --name base --items guard-pool.jsonl
    modal run makes_sense/modal_app.py::student_train --student A
    modal run makes_sense/modal_app.py::student_train --student LM --overrides "--num_train_epochs=60"
    modal run makes_sense/modal_app.py::student_train --student B --teacher-preds preds-base.jsonl
    modal run makes_sense/modal_app.py::student_train --student C --teacher-preds preds-tuned.jsonl
    modal run makes_sense/modal_app.py::teach --model <teacher> --name grpo2 --items complete-inputs.jsonl
    modal run makes_sense/modal_app.py::student_train --student LM --name grpo2 \
        --continuations continuations-grpo2.jsonl --overrides "--num_train_epochs=100"
    modal run makes_sense/modal_app.py::student_train --student LM --name S2 --size S2 --windows --hold-out 2000 \
        --overrides "--max_steps=12000 --learning_rate=1.5e-3"           # one point of the size curve

Training runs the Halo inside Halo's 1.3.1 image, the release `base_commit` is on, with this package and its
configs added beside it; nothing in Halo itself is changed. Serving uses Halo's vLLM image of the same release.
Every step has a time limit well under what a stuck run would cost; the budget is $25 of Modal credit, checked with
`modal billing summary` before each launch. Files live on the Modal volume `halo-runs`, mounted at /mnt/halo. Needs the Modal secret `huggingface-secret`; the
White Circle step is its own app (modal_whitecircle.py), so this one runs without `whitecircle-secret`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

from makes_sense.base_model import BASE_MODEL, BASE_REVISION

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
GPU = "H100!"  # "!" keeps Modal from upgrading to an H200, so the hardware we report is the hardware we ran
STUDENT_GPU = "L4"  # a 36k-parameter student does not need an H100
ROOT = "/mnt/halo"
WORK = f"{ROOT}/makes-sense"
CODE = "/root/code"  # this package, beside (not inside) Halo's checkout at /workspace
PORT = 8000

app = modal.App("makes-sense")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name("huggingface-secret")]
_env = {
    "HF_HOME": f"{ROOT}/hf",
    "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
    "TMPDIR": f"{ROOT}/tmp",
    "HF_XET_HIGH_PERFORMANCE": "1",  # faster Hub downloads (Modal's model-weights guide)
}
_package = Path(__file__).parent

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            **_env,
            "PYTHONPATH": f"/workspace:{CODE}",  # Halo's checkout, then this package
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_DATA_ROOT": ROOT,
        }
    )
    .add_local_dir(_package, f"{CODE}/makes_sense", ignore=["**/__pycache__", "tests"])
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # The image's PYTHONPATH loads Halo's vLLM patches first; Modal's client goes into the image's own packages.
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({**_env, "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_dir(_package, f"{CODE}/makes_sense", ignore=["**/__pycache__", "tests"])
    .add_local_python_source("makes_sense")  # this file imports makes_sense.base_model when the container starts
)


def _run(*args: str, cwd: str = CODE) -> None:
    sys.stdout.write("$ " + " ".join(args) + "\n")
    sys.stdout.flush()
    subprocess.run(args, cwd=cwd, check=True)


def _serve(model: str, seed: int) -> subprocess.Popen:
    """Start vLLM on `model` as served name `m`, and wait until it answers. The base model loads at BASE_REVISION."""
    for sub in ("hf", "hf/datasets", "tmp"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)
    revision = ["--revision", BASE_REVISION] if model == BASE_MODEL else []
    server = subprocess.Popen(
        ["vllm", "serve", model, "--served-model-name", "m", "--port", str(PORT), "--seed", str(seed), *revision]
        + ["--max-model-len", "2048", "--gpu-memory-utilization", "0.85"]
    )
    deadline = time.time() + 1800
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as response:
                if response.status == 200:
                    return server
        except OSError:
            time.sleep(5)
    server.kill()
    raise TimeoutError("vLLM did not become ready in 30 minutes")


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=90 * 60)
def score(model: str, name: str, seed: int = 0, sets: str = "*") -> str:
    """Serve `model` and score it on the eval files matching `sets` (a glob such as `guard-*`); predictions go to
    <WORK>/preds/<name>-<set>.jsonl."""
    server = _serve(model, seed)
    try:
        preds = Path(WORK, "preds")
        preds.mkdir(parents=True, exist_ok=True)
        for items in sorted(Path(WORK, "eval_sets").glob(f"{sets}-seed*.jsonl")):
            out = preds / f"{name}-{items.name}"
            _run(
                "python3",
                "-m",
                "makes_sense.eval.predict",
                "--items",
                str(items),
                "--backend",
                "openai",
                "--model",
                "m",
                "--base-url",
                f"http://localhost:{PORT}/v1",
                "--seed",
                str(seed),
                "--out",
                str(out),
            )
        table = subprocess.run(
            ["python3", "-m", "makes_sense.eval.report", "--items", f"{WORK}/eval_sets", "--preds", str(preds)],
            cwd=CODE,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        Path(WORK, "report.md").write_text(table)
        return table
    finally:
        server.terminate()
        volume.commit()


@app.function(image=halo_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=90 * 60)
def judge(model: str, name: str, items: str = "", out: str = "preds-judge") -> None:
    """The judges' command (eval/run.py) in Halo's own image, on the shipped eval sets or <WORK>/<items>:
    predictions go to <WORK>/<out>."""
    sets = ["--items", f"{WORK}/{items}"] if items else []
    try:
        _run("python", "-m", "makes_sense.eval.run", "--model", model, "--name", name, *sets, "--out", f"{WORK}/{out}")
    finally:
        volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=60 * 60)
def label(model: str = f"{ROOT}/checkpoints/teacher-sft1-e2b-lora-merged", seed: int = 0) -> None:
    """Label the completion cuts from the pass-1 teacher's own samples, then merge every task into sft.jsonl."""
    server = _serve(model, seed)
    try:
        train = f"{WORK}/train"
        _run(
            "python3",
            "-m",
            "makes_sense.data.label_complete",
            "--candidates",
            f"{train}/complete-candidates.jsonl",
            "--base-url",
            f"http://localhost:{PORT}/v1",
            "--model",
            "m",
            "--seed",
            str(seed),
            "--out",
            f"{train}/complete.jsonl",
        )
        _run(
            "python3",
            "-m",
            "makes_sense.data.mix",
            "--rows",
            f"{train}/complete.jsonl",
            f"{train}/fix.jsonl",
            f"{train}/guard.jsonl",
            "--out",
            train,
            "--seed",
            str(seed),
        )
    finally:
        server.terminate()
        volume.commit()


@app.function(image=halo_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=3 * 3600)
def sft(config: str = "makes_sense/configs/teacher-sft-e2b-lora.yaml", overrides: str = "") -> None:
    """Halo SFT from the image's own Halo checkout, with `config` from this package and `--key=value` overrides."""
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        Path(ROOT, sub).mkdir(parents=True, exist_ok=True)
    try:
        _run("python", "scripts/training/sft.py", f"{CODE}/{config}", *overrides.split(), cwd="/workspace")
    finally:
        volume.commit()


@app.function(image=halo_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=30 * 60)
def merge(adapter: str) -> str:
    """Fold a LoRA adapter into its base model, for serving and for the next training step.

    `adapter` is a run's output folder; Halo leaves the final adapter in its last checkpoint-N, so that is used
    when the folder itself holds none. The result goes to `<adapter>-merged`.
    """
    out = adapter.rstrip("/") + "-merged"
    if not Path(adapter, "adapter_config.json").exists():
        steps = sorted(Path(adapter).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if not steps:
            raise FileNotFoundError(f"no adapter in {adapter} or its checkpoints")
        adapter = str(steps[-1])
    try:
        _run(
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter,
            "--output_dir",
            out,
            cwd="/workspace",
        )
        return out
    finally:
        volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=60 * 60)
def grpo_sample(model: str = f"{ROOT}/checkpoints/teacher-sft-e2b-lora-merged", seed: int = 0) -> None:
    """Sample the SFT teacher's answers to the RL prompts and reward them in keystrokes (grpo.jsonl)."""
    server = _serve(model, seed)
    try:
        train = f"{WORK}/train"
        _run(
            "python3",
            "-m",
            "makes_sense.rl.sample",
            "--prompts",
            f"{train}/rl-prompts.jsonl",
            "--base-url",
            f"http://localhost:{PORT}/v1",
            "--model",
            "m",
            "--seed",
            str(seed),
            "--out",
            f"{train}/grpo.jsonl",
        )
    finally:
        server.terminate()
        volume.commit()


@app.function(image=halo_image, volumes={ROOT: volume}, timeout=600)
def keys_only() -> None:
    """Without White Circle: train on the keystroke rewards alone (grpo-final.jsonl = grpo.jsonl)."""
    train = Path(WORK, "train")
    (train / "grpo-final.jsonl").write_text((train / "grpo.jsonl").read_text())
    volume.commit()


@app.function(image=halo_image, volumes={ROOT: volume}, timeout=600)
def keep_tasks(tasks: str = "complete,guard", out: str = "grpo-final-complete-guard.jsonl") -> str:
    """The groups of grpo-final.jsonl whose task is in `tasks` (comma-separated), written to train/`out`."""
    train = Path(WORK, "train")
    chosen = set(tasks.split(","))
    lines = [line for line in (train / "grpo-final.jsonl").read_text().splitlines() if line.strip()]
    kept = [line for line in lines if json.loads(line)["task"] in chosen]
    (train / out).write_text("".join(line + "\n" for line in kept))
    volume.commit()
    return f"{len(kept)} of {len(lines)} groups -> {out}"


@app.function(image=halo_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=3 * 3600)
def grpo(config: str = "makes_sense/configs/teacher-grpo-e2b-lora.yaml", overrides: str = "") -> None:
    """Halo offline GRPO from the image's own Halo checkout."""
    try:
        _run("python", "scripts/training/grpo/offline.py", f"{CODE}/{config}", *overrides.split(), cwd="/workspace")
    finally:
        volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={ROOT: volume}, secrets=secrets, timeout=90 * 60)
def teach(model: str, name: str, seed: int = 0, items: str = "inputs.jsonl") -> None:
    """A teacher answers `items` in the student folder (its inputs, or the guard pool); its answers become student
    B's or C's labels, in `preds-<name>.jsonl` for the inputs and `<items stem>-preds-<name>.jsonl` otherwise."""
    server = _serve(model, seed)
    try:
        student = f"{WORK}/student"
        _run(
            "python3",
            "-m",
            "makes_sense.eval.predict",
            "--items",
            f"{student}/{items}",
            "--backend",
            "openai",
            "--model",
            "m",
            "--base-url",
            f"http://localhost:{PORT}/v1",
            "--seed",
            str(seed),
            "--out",
            f"{student}/preds-{name}.jsonl"
            if items == "inputs.jsonl"
            else f"{student}/{Path(items).stem}-preds-{name}.jsonl",
        )
    finally:
        server.terminate()
        volume.commit()


@app.function(image=halo_image, gpu=STUDENT_GPU, volumes={ROOT: volume}, timeout=4 * 3600)
def student_train(
    student: str,
    teacher_preds: str = "",
    overrides: str = "",
    name: str = "",
    continuations: str = "",
    size: str = "S0",
    windows: bool = False,
    hold_out: int = 0,
    inputs: str = "inputs.jsonl",
    more_lines: str = "",
) -> None:
    """Build student `student`'s rows (A: no teacher; B, C: `teacher_preds` on `inputs`; LM: its lines alone, plus
    `continuations` when given; `windows` covers each line whole, `hold_out` keeps lines out, `more_lines` adds lines
    that are never held out), prepare them, train a `size` student (arch.SIZES) from scratch; files and checkpoint are
    named `<student>-<name>`."""
    folder = f"{WORK}/student"
    tag = f"{student}-{name}" if name else student
    arch = f"{WORK}/student-arch-{tag}"  # one per run: runs of one size may start together
    rows = f"{folder}/rows-{tag}.jsonl"
    prep = f"{folder}/prep-{tag}"
    preds = ["--preds", f"{folder}/{teacher_preds}"] if teacher_preds else []
    extra = ["--continuations", f"{folder}/{continuations}"] if continuations else []
    extra += ["--windows"] if windows else []
    extra += ["--hold-out", str(hold_out)] if hold_out else []
    extra += ["--more-lines", f"{folder}/{more_lines}"] if more_lines else []
    try:
        _run("python", "-m", "makes_sense.student.arch", "--size", size, "--out", arch)
        _run(
            "python",
            "-m",
            "makes_sense.student.rows",
            "--student",
            student,
            "--inputs",
            f"{folder}/{inputs}",
            "--lines",
            f"{folder}/lines.jsonl",
            *preds,
            *extra,
            "--out",
            rows,
        )
        _run(
            "python",
            "scripts/before_training/prepare_dataset.py",
            "--input",
            rows,
            "--output",
            prep,
            "--model_name_or_path",
            arch,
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
            cwd="/workspace",
        )
        template = Path(CODE, "makes_sense/configs/student-scratch.yaml").read_text()
        config = Path(folder, f"student-{tag}.yaml")  # `dataset` cannot be set on Halo's command line
        config.write_text(template.replace("/student/prep-A", f"/student/prep-{tag}"))
        _run(
            "python",
            "scripts/training/sft.py",
            str(config),
            f"--output_dir={ROOT}/checkpoints/student-{tag}",  # Halo refuses a repeat
            f"--model_name_or_path={arch}",  # the template names the keyboard's size
            *overrides.split(),
            cwd="/workspace",
        )
    finally:
        volume.commit()
