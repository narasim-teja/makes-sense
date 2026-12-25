"""The page's inputs (firmware/web_inputs.py): how many words they carry, and the count they state."""

from __future__ import annotations

import json

import pytest

from makes_sense.firmware import web_inputs
from makes_sense.student import packed_words

WORDS = ["the", "you", "keyboard", "tomorrow", "slip"]
STUDENT = b"MKS1" + bytes([43, 24, 5, 4, 64, 64])  # the header is all that web_inputs reads of a packed student


@pytest.mark.parametrize(("asked", "carried"), [([], 3), (["--count", "2"], 2)])
def test_the_page_carries_its_boards_word_count_unless_asked_for_another(tmp_path, monkeypatch, asked, carried):
    board = tmp_path / "boards" / "small"
    board.mkdir(parents=True)
    facts = "".join(f"{key} = 1\n" for key in web_inputs.CHIP_FACTS)
    (board / "device.toml").write_text(f"{facts}words = 3\n")
    monkeypatch.setattr(web_inputs, "HERE", tmp_path)
    for name, data in {"student.bin": STUDENT, "words.txt": "\n".join(WORDS).encode(), "guard.bin": b"guard"}.items():
        (tmp_path / name).write_bytes(data)
    inputs = [
        f"--{flag}={tmp_path / name}"
        for flag, name in (("model", "student.bin"), ("words", "words.txt"), ("guard", "guard.bin"))
    ]
    web_inputs.main([*inputs, "--board=small", f"--out={tmp_path / 'web' / 'public'}", *asked])
    stated = json.loads((tmp_path / "web" / "src" / "generated" / "facts.json").read_text())
    assert stated["words"] == carried
    assert (tmp_path / "web" / "public" / "words.bin").read_bytes() == packed_words.pack(WORDS[:carried])
