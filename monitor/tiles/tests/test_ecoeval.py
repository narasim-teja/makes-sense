"""The evaluation (tiles.ecoeval) on a few lands for a few steps: what each run is, and what is printed."""

import sys

import numpy as np
import pytest

from tiles import ecoeval, ecolearn
from tiles import ecosystem as eco
from tiles.chip import blob

LANDS = ecoeval.Lands(2, 90)


@pytest.fixture(scope="module")
def runs() -> dict[str, np.ndarray]:
    return ecoeval.compared(LANDS, blob.model())


def test_every_climate_is_there_on_lands_training_does_not_use(runs):
    assert LANDS.seeds.min() >= ecolearn.SEEDS
    assert LANDS.biomes[-1] is eco.HILLS and len(LANDS.biomes) == 2 * len(ecoeval.CLIMATES)
    assert all(
        r.shape == (10, len(ecoeval.MEASURES)) and np.isfinite(r).all() for r in runs.values()
    )


def test_the_twin_is_the_same_land_under_other_draws(runs):
    assert (runs["rule"] != runs["twin"]).any()
    assert np.array_equal(ecoeval.lived(LANDS), runs["rule"])
    first = [ecoeval.lived(ecoeval.Lands(2, 1), twin=t)[:, 4] for t in (False, True)]
    assert np.abs(first[0] - first[1]).max() <= 2  # the plants it starts with, but for one step's


def test_a_land_lives_the_same_whatever_is_stepped_with_it(runs):
    alone = ecoeval.lived(LANDS, blob.model(), its=slice(3, 4))
    assert np.array_equal(alone[0], runs["model"][3])


def test_the_model_is_run_and_not_the_rule(runs):
    assert (runs["model"] != runs["rule"]).any()


def test_a_catch_is_counted_once_and_by_the_year(monkeypatch):
    """A caught animal stays so for one step (tiles.ecosystem)."""

    def step(w, action):
        w.creature[:, 0, eco.MODE] = eco.CAUGHT if w.t[0] % 2 else eco.GRAZE
        w.t[:] = w.t[0] + 1

    monkeypatch.setattr(eco, "step", step)
    caught = ecoeval.lived(ecoeval.Lands(2, 100))[:, -1]
    assert (caught == 50 * eco.DAY * eco.YEAR_DAYS / 100).all()


def test_the_command_prints_three_rows_a_climate(monkeypatch, capsys):
    argv = ["ecoeval", "--years", "0.002", "--lands", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    ecoeval.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 * len(ecoeval.CLIMATES)
    assert [line.split()[0] for line in lines[2:5]] == ["rule", "twin", "model"]
