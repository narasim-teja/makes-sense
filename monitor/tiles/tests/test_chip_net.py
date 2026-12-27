"""c/eco_net.c against tiles.ecointeger's rule, every word of the state, built for the computer at hand; the draws, the clocks, the
plan and the blob. The model is the one the monitor and the page run (blob.MODEL)."""

import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
from host import built

from tiles import ecointeger, ecomodel
from tiles import ecosystem as eco
from tiles.chip import blob, plan, reference
from tiles.chip.ram import Area, Regions

EVERY = [*eco.BIOMES.values(), eco.HILLS]
# every button, held for a while and one step at a time, between idle stretches
BUTTONS = (
    "0" * 40 + "1" * 30 + "0" * 20 + "2" * 30 + "0" * 20 + "3" * 25 + "0" * 30 + "4" * 25 + "0" * 20
)
BUTTONS += "01203400102030401234" * 4


@pytest.fixture(scope="module")
def trained() -> ecointeger.Params:
    return blob.model()


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    return built(tmp_path_factory.mktemp("eco"), "eco_host.c", "eco_net.c")


def run_c(host: Path, p: ecointeger.Params, land: int, buttons: str) -> np.ndarray:
    raw = host.with_name("blob.bin")
    raw.write_bytes(blob.blob(p, EVERY))
    out = subprocess.run(
        [str(host), str(raw), str(land), buttons], capture_output=True, text=True, check=True
    )
    return np.array([line.split() for line in out.stdout.splitlines()], np.uint32)


def assert_same(got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape
    bad = np.argwhere(got != want)
    assert not len(bad), f"step {bad[0][0]}: words {bad[bad[:, 0] == bad[0][0]][:8, 1]} differ"


def test_c_is_the_rule_in_every_climate(host, trained):
    want = reference.played(trained, EVERY, BUTTONS)
    assert len(BUTTONS) >= 300
    for land in range(len(EVERY)):
        assert_same(run_c(host, trained, land, BUTTONS), want[:, land])


def test_c_is_the_rule_on_a_model_never_trained(host):
    """Its decisions are near chance: creatures are caught, fed on, born and gone, and plants change kind, all the time."""
    p = blob.untrained(1)
    want = reference.played(p, EVERY, BUTTONS)
    for land in range(len(EVERY)):
        assert_same(run_c(host, p, land, BUTTONS), want[:, land])


def test_the_clocks_are_the_rules():
    w = eco.new([0] * 97, [eco.HILLS] * 97)
    for first in range(0, eco.DAY * eco.YEAR_DAYS, 97):
        w.t = np.arange(first, first + 97)
        s = ecointeger.Ints.of(ecomodel.State.of(w, np.zeros(97, int)))
        assert s.turn.tolist() == [reference.turns(int(t)) for t in w.t]


def test_every_decision_has_a_draw_of_its_own():
    u = reference.decisions(5, 77)
    used = np.concatenate([u[: eco.SLOTS].ravel(), u[eco.SLOTS :, 0]])
    assert len(set(used.tolist())) == len(used) == eco.SLOTS * 6 + eco.COLS
    assert not u[eco.SLOTS :, 1:].any()


def test_the_plan_fits_the_least_room_it_says_it_needs():
    sizes = plan.needs()
    plan.check(Regions.one(0, sizes))
    print(sizes)  # bytes, by region: pytest -s
    for name in sizes:
        with pytest.raises(AssertionError):
            plan.check(Regions.one(0, {**sizes, name: sizes[name] - 4}))


def test_the_regions_may_lie_anywhere():
    sizes = plan.needs()
    apart = [Area(0x1000 * k * k + 0x40000 * k, n) for k, n in enumerate(sizes.values(), 1)]
    plan.check(Regions(**dict(zip(sizes, apart, strict=True))))


def test_the_blobs_layout_depends_only_on_the_shapes():
    blobs = [blob.blob(blob.untrained(seed)) for seed in (0, 1)]
    assert len(blobs[0]) == len(blobs[1])
    off = {}
    at = blob.HEADER
    for name, a in blob.parts(blob.untrained(1), EVERY):
        off[name] = at
        at += blob.four(a.nbytes)
    assert off == blob.layout()


@pytest.mark.parametrize("p", [blob.model(), blob.untrained(3)], ids=["kept", "untrained"])
def test_a_blob_holds_its_model_whole(p):
    raw = blob.blob(p)
    q = blob.parameters(raw)
    assert blob.blob(q) == raw
    for name, layer in p.layers.items():
        its = q.layers[name]
        assert (its.w == layer.w).all() and its.w.dtype == layer.w.dtype
        assert (its.in_shift is None) == (layer.in_shift is None)
        assert layer.in_shift is None or (its.in_shift == layer.in_shift).all()
        assert (its.rq.lo, its.rq.hi) == (layer.rq.lo, layer.rq.hi)
        for field in ("m", "pre", "sat", "shift", "b"):
            assert (getattr(its.rq, field) == getattr(layer.rq, field)).all(), (name, field)


def test_what_is_not_a_blob_of_this_program_is_refused(tmp_path):
    raw = blob.MODEL.read_bytes()

    def headed(body: bytes) -> bytes:
        words = (blob.MAGIC, blob.HEADER + len(body), zlib.crc32(body), 4)
        return b"".join(x.to_bytes(4, "little") for x in words) + body

    body = raw[blob.HEADER :]
    assert headed(body) == raw
    for bad, why in (
        (b"\0" * len(raw), "magic"),
        (raw[:-4], "bytes long"),
        (raw[:5000] + bytes([raw[5000] ^ 1]) + raw[5001:], "CRC-32"),
        (headed(body + bytes(4)), "laid out"),
        (headed(bytes([body[0] ^ 1]) + body[1:]), "tables"),
    ):
        (tmp_path / "model.bin").write_bytes(bad)
        with pytest.raises(blob.BlobError, match=why):
            blob.model(tmp_path / "model.bin")
