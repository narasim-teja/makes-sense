"""Training (tiles.ecolearn): its command line, and that a run learns, rounds and loads again."""

import json

import pytest

from tiles import ecolearn


def test_the_command_line_has_every_number_of_the_config(tmp_path):
    out, device, cfg = ecolearn.options(
        [str(tmp_path), "--steps", "7", "--rounds", "0.5", "--watch", "3"]
    )
    assert out == tmp_path and device == ecolearn.best_device()
    assert cfg == ecolearn.Config(steps=7, rounds=0.5, watch=3)


def test_a_schedule_with_no_room_to_watch_the_ranges_is_refused(capsys):
    """The ranges are taken over `watch` steps before the rounding begins, or the chip's integers have none."""
    with pytest.raises(SystemExit):
        ecolearn.options(["OUT", "--steps", "60"])
    assert "at least 770 steps" in capsys.readouterr().err
    assert ecolearn.Config(steps=770).begins == 500
    ecolearn.Config(steps=60, rounds=1)  # it never rounds, so watches nothing


def test_a_short_run_learns_rounds_and_loads(tmp_path):
    cfg = ecolearn.Config(worlds=4, steps=20, batch=16, ring=200, warm=5, watch=5, rounds=0.5)
    kept = ecolearn.train(cfg, tmp_path, "cpu")
    m = ecolearn.load(tmp_path)
    assert m.col1.rounding and (m.col1.weight == kept.col1.weight).all()
    assert json.loads((tmp_path / "log.json").read_text()) == []  # a line every 500 steps
    assert {p.name for p in (tmp_path / "code").iterdir()} == {
        "ecosystem.py",
        "ecomodel.py",
        "ecoloss.py",
        "ecolearn.py",
    }
