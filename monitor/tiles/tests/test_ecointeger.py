"""The model in integers (tiles.ecointeger) against the float model: every input the same number, a step the same step."""

import numpy as np
import pytest
import torch

from tiles import ecointeger, ecolearn, ecomodel
from tiles import ecosystem as eco


@pytest.fixture(scope="module")
def moment():
    """States of many climates and buttons, some with prey just caught."""
    rng = np.random.default_rng(0)
    w = eco.new(range(48), [eco.training_biome(rng) for _ in range(48)])
    for _ in range(700):
        eco.step(w, np.zeros(48, int))
    for k in range(0, 48, 5):
        prey = np.nonzero(
            (w.creature[k, :, eco.WHO] == eco.SMALL) & (w.creature[k, :, eco.ALIVE] > 0)
        )[0]
        w.creature[k, prey[:1], eco.MODE] = eco.CAUGHT
    return ecomodel.State.of(w, rng.integers(0, 5, 48))


def real(g):
    return g.x.double().numpy() * g.unit


def same(name, ints, floats, tol=2e-3):
    a, b = real(ints), floats.double().numpy()
    assert a.shape == b.shape, name
    bad = np.argwhere(np.abs(a - b) > tol)
    assert not len(bad), (name, sorted({int(i[-1]) for i in bad})[:12], np.abs(a - b).max())


def test_every_input_is_the_float_models(moment):
    s = ecointeger.Ints.of(moment)
    # the dawn and dusk ramps are 20 times the daylight, whose last bits are 1 / 2**14
    same("common", ecointeger.common(s), ecomodel.Student._common(moment), 5e-3)
    same("pooled", ecointeger.pooled(s), ecomodel.Student._pooled(moment))
    same("columns", ecointeger.columns(s), ecomodel.Student._columns(moment))
    a, b = ecointeger.sense(s), ecomodel.sense(moment)
    assert (a.alive == b.alive).all() and (a.eats == b.eats).all()
    same("senses", a.features, b.features, 6e-3)


def test_no_input_passes_the_most_it_was_said_to_reach(moment):
    s = ecointeger.Ints.of(moment)
    for g in (
        ecointeger.common(s),
        ecointeger.pooled(s),
        ecointeger.columns(s),
        ecointeger.sense(s).features,
    ):
        assert (np.abs(real(g)).reshape(-1, len(g.top)).max(0) <= g.top * 2 + 1e-6).all()


def test_a_step_is_the_float_students(moment):
    torch.manual_seed(0)
    m = ecomodel.Student(moment).eval()
    m.rounded("watching", True)
    draws = ecolearn.draws(np.random.default_rng(1), 48, "cpu")
    m.step(moment, draws)
    m.rounded("watching", False)
    p = ecointeger.quantize(m, moment)
    m.rounded("rounding", True)
    a, b = ecointeger.Student(p).step(moment, draws), m.step(moment, draws)
    assert (a.glob - b.glob).abs().max() < 1e-3
    assert (a.column - b.column).abs()[..., [0, 2, 3, 4]].quantile(0.99) < 2e-3
    both = (a.creature[..., 0] == b.creature[..., 0]).float().mean()
    assert both > 0.98


def _rows(w: torch.Tensor) -> np.ndarray:
    """A layer's weights as the chip lays them: a row an output, a convolution's taps side by side."""
    w = w.detach().double()
    return (w.transpose(1, 2).flatten(1) if w.dim() == 3 else w).numpy()


def test_training_rounds_every_weight_as_the_chip_does(moment):
    torch.manual_seed(0)
    m = ecomodel.Student(moment).eval()
    m.rounded("watching", True)
    m.step(moment, ecolearn.draws(np.random.default_rng(0), len(moment.third), "cpu"))
    m.rounded("watching", False)
    ecointeger.align(m, moment)
    m.rounded("rounding", True)
    p, layers = ecointeger.quantize(m, moment), ecointeger.modules(m)
    assert set(layers) == set(p.layers)
    for name, layer in layers.items():
        reads = p.reads[name]
        folded = lambda w, reads=reads: _rows(w) * reads
        exact = folded(layer.weight)
        unit = np.abs(exact).max(1, keepdims=True) / (32767 if layer.wide else 127)
        off = np.abs(folded(layer.used_weight()) / unit - p.layers[name].w) > 0.02
        # one half way between two integers may go to the other in training's 32-bit floats
        half = np.abs(np.abs(exact / unit) % 1 - 0.5) < 0.01
        assert not (off & ~half).any(), name
