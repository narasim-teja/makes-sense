"""What the launchers upload and pass on: one list of what stays behind, and flags the job's own parser reads back."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from makes_sense import hf_jobs
from makes_sense.student.training import LEFT_OUT

KEPT = (
    "a.py",
    "configs/run.yaml",
    "eval/build.py",
    "eval_sets/guard-seed1.jsonl",
    "firmware/build.py",
    "firmware/boards/one/device.toml",
)
LEFT = (
    "__pycache__/a.pyc",
    "rl/__pycache__/b.pyc",
    "tests/test_a.py",
    "firmware/qmk_firmware/lib/python/cli.py",
    "firmware/qmk_firmware.partial/Makefile",
    "firmware/toolchain/bin/gcc",
    "firmware/toolchain.partial/a.tar.xz",
    "firmware/build/one/build.log",
    "web/node_modules/three/index.js",
    "web/wasi-sdk/bin/clang",
    "web/dist/index.html",
)


def test_a_hugging_face_job_gets_the_package_without_what_is_left_out(tmp_path):
    for name in (*KEPT, *LEFT):
        path = tmp_path / "makes_sense" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    with tarfile.open(tmp_path / "package.tar", "w") as tar:
        tar.add(tmp_path / "makes_sense", "makes_sense", filter=hf_jobs._source_only)
    with tarfile.open(tmp_path / "package.tar") as tar:
        packed = {str(PurePosixPath(m.name).relative_to("makes_sense")) for m in tar if m.isfile()}
    assert packed == set(KEPT)


def test_modal_leaves_out_the_same_files():
    modal = pytest.importorskip("modal", reason="needs the modal extra")
    from makes_sense.modal_app import _left_out  # noqa: PLC0415  (needs modal)

    assert len(_left_out) == len(LEFT_OUT)
    ignored = modal.FilePatternMatcher(*_left_out)
    assert [name for name in (*KEPT, *LEFT) if not ignored(Path(name))] == list(KEPT)


@pytest.mark.parametrize("overrides", ["", "--seed=1", "--num_train_epochs=100 --seed=1"])
def test_a_jobs_overrides_reach_its_training_step_however_many_there_are(overrides):
    parser = argparse.ArgumentParser()
    hf_jobs._run_arguments(parser)
    asked = parser.parse_args(["--tag", "LM-s1", "--windows", f"--overrides={overrides}"])
    assert parser.parse_args(hf_jobs._run_flags(asked)) == asked
