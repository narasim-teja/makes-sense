"""A new world on the chip: c/eco_net.c's eco_new against tiles.ecostart, every word, built for the computer."""

import subprocess

import numpy as np
import pytest
from host import built
from test_chip_net import EVERY

from tiles import ecostart
from tiles import ecosystem as eco
from tiles.chip import blob, reference, state


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Asks the C for worlds: (biome, seed, ms) rows to its rows of words. It stops at any signed overflow."""
    d = tmp_path_factory.mktemp("start")
    exe = built(d, "start_host.c", "eco_net.c")
    (d / "blob.bin").write_bytes(blob.blob(blob.untrained(), EVERY))

    def ask(rows):
        text = "\n".join(" ".join(map(str, r)) for r in rows)
        out = subprocess.run(
            [str(exe), str(d / "blob.bin")], input=text, capture_output=True, text=True, check=True
        )
        return np.array([line.split() for line in out.stdout.splitlines()], np.uint32)

    return ask


def words(biome: int, seed: int, ms: int) -> np.ndarray:
    """What the C prints, by the rule."""
    w, s = reference.start([EVERY[biome]], seed)
    ground = (s.ground[0].numpy() & 0xFFFFFFFF).astype(np.uint32)
    land = [state.lands([EVERY[biome]])[0], ground, state.pack(s)]
    return np.concatenate([[w.t[0], ecostart.next_seed(seed, ms)], *land]).astype(np.uint32)


def test_c_makes_the_rules_world_from_any_seed(made):
    rng = np.random.default_rng(7)
    seeds = [0, state.SEED, ecostart.SEEDS - 1, *rng.integers(0, ecostart.SEEDS, 57).tolist()]
    rows = [(b, s, int(rng.integers(0, 2**32))) for s in seeds for b in range(len(EVERY))]
    got = made(rows)
    assert got.shape == (len(rows), 2 + state.LAND_WORDS + state.STATE_WORDS)
    for row, g in zip(rows, got, strict=True):
        bad = np.flatnonzero(g != words(*row))
        assert not len(bad), (row, bad[:8])


def test_the_blob_holds_a_biomes_numbers_and_no_world():
    lands = state.lands(EVERY)
    assert lands.shape == (len(EVERY), state.BIOME_WORDS)
    halves = np.frombuffer(lands[1].tobytes(), "<i2") / 2**14
    b = EVERY[1]
    want = np.concatenate([b.climate.array(), *(s.array() for s in b.species)])
    assert np.abs(halves - want).max() < 1e-4
    assert state.BIOME_WORDS * 2 == state.CLIMATE + eco.SPECIES * state.TRAITS
