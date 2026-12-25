"""The firmware build's own steps, without QMK or a compiler: its setup, its word count, and what it imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from makes_sense.eval import gate
from makes_sense.firmware import build
from makes_sense.student import packed_words


def _git(*args: str, cwd: Path) -> str:
    who = ["-c", "user.name=a", "-c", "user.email=a@example.org"]
    return subprocess.run(["git", *who, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _repository(folder: Path, submodule: Path | None = None) -> Path:
    folder.mkdir()
    _git("init", "-q", cwd=folder)
    (folder / "file.txt").write_text(folder.name)
    if submodule:
        _git("submodule", "add", "-q", f"file://{submodule}", "lib/inner", cwd=folder)
    _git("add", ".", cwd=folder)
    _git("commit", "-q", "-m", "one", cwd=folder)
    return folder


def test_a_stopped_setup_starts_again_and_qmks_submodules_survive_the_move(tmp_path, monkeypatch):
    settings = {"protocol.file.allow": "always"}  # git refuses submodules from this computer's own files
    settings[f"url.file://{tmp_path / 'qmk'}.insteadOf"] = "https://github.com/qmk/qmk_firmware.git"
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings)))
    for i, (key, value) in enumerate(settings.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{i}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{i}", value)
    qmk = _repository(tmp_path / "qmk", _repository(tmp_path / "middle", _repository(tmp_path / "deep")))
    (tmp_path / "toolchain").mkdir()
    place = tmp_path / "fetched" / "qmk_firmware"
    monkeypatch.setattr(build, "QMK", place)
    monkeypatch.setattr(build, "TOOLCHAIN", tmp_path / "toolchain")
    monkeypatch.setattr(build, "QMK_COMMIT", _git("rev-parse", "HEAD", cwd=qmk).strip())
    run = build._run

    def stopped(*args: str, cwd: Path | None = None) -> None:
        if "submodule" in args:
            raise KeyboardInterrupt
        run(*args, cwd=cwd)

    monkeypatch.setattr(build, "_run", stopped)
    with pytest.raises(KeyboardInterrupt):
        build.setup()
    assert not place.exists()
    monkeypatch.setattr(build, "_run", run)
    build.setup()
    assert [p.name for p in place.parent.iterdir()] == ["qmk_firmware"]
    assert (place / "lib/inner/lib/inner/file.txt").read_text() == "deep"
    states = _git("submodule", "status", "--recursive", cwd=place).splitlines()
    assert len(states) == 2 and all(state.startswith(" ") for state in states)  # " ": at the commit asked for
    assert _git("status", "--porcelain", cwd=place) == ""


def test_a_toolchain_download_that_stops_leaves_nothing_that_looks_ready(tmp_path, monkeypatch):
    (tmp_path / "qmk").mkdir()
    monkeypatch.setattr(build, "QMK", tmp_path / "qmk")
    monkeypatch.setattr(build, "TOOLCHAIN", tmp_path / "toolchain")

    def stopped(_url: str, path: Path) -> None:
        path.write_bytes(b"half")
        raise OSError("connection lost")

    monkeypatch.setattr(build.urllib.request, "urlretrieve", stopped)
    with pytest.raises(OSError, match="connection lost"):
        build.setup()
    assert not (tmp_path / "toolchain").exists()


def test_a_word_list_shorter_than_asked_for_is_refused_everywhere(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("the\nof\nand\n")
    assert packed_words.first_words(words, 2) == ["the", "of"]
    pack = ["--words", str(words), "--count", "4", "--out", str(tmp_path / "words.bin")]
    folders = ["--items", str(tmp_path), "--preds", str(tmp_path), "--backend", "base"]
    for command in (
        lambda: build.packed_word_list(words, 4),
        lambda: packed_words.main(pack),
        lambda: gate.main([*folders, "--words", str(words), "--size", "4"]),
    ):
        with pytest.raises(SystemExit, match="holds 3 words, not the 4 asked for"):
            command()


def test_what_ci_runs_under_plain_python_needs_only_the_standard_library():
    """The workflow calls these with python3, not uv: -I and -S leave out every installed package."""
    modules = ("makes_sense.firmware.build", "makes_sense.firmware.web_inputs", "makes_sense.web.tests.transcripts")
    code = f"import sys; sys.path.insert(0, {str(Path(__file__).parents[2])!r})\n" + "\n".join(
        f"import {module}" for module in modules
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True)
