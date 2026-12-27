"""The model (tiles.ecomodel): it senses what the teacher senses, whatever order the slots are in, is told of a climate only in
numbers, and its worlds stay worlds."""

import copy

import numpy as np
import pytest
import torch

from tiles import ecolearn, ecoloss, ecomodel
from tiles import ecosystem as eco


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    w = eco.new(range(24), [eco.training_biome(rng) for _ in range(24)])
    for _ in range(400):
        eco.step(w, np.zeros(24, int))
    return w


def model(w):
    torch.manual_seed(0)
    return ecomodel.Student(ecomodel.State.of(w, np.zeros(len(w.t), int))).eval()


def test_the_order_of_the_other_slots_does_not_matter(world):
    """What a creature does is the same wherever the others stand in the list (its own draws moved with it)."""
    m = model(world)
    s = ecomodel.State.of(world, np.zeros(24, int))
    order = torch.randperm(eco.SLOTS, generator=torch.Generator().manual_seed(1))
    shuffled = copy.deepcopy(s)
    shuffled.creature = s.creature[:, order]
    a = eco.NOISE_GLOBAL + eco.COLS * eco.NOISE_COLUMN
    own = s.noise[:, a:].view(24, eco.SLOTS, -1)[:, order]
    shuffled.noise = torch.cat([s.noise[:, :a], own.flatten(1)], 1)
    alive = ecomodel.sense(s).alive[:, order]
    with torch.no_grad():
        one, two = m(s)["do"][:, order], m(shuffled)["do"]
    assert alive.any() and torch.allclose(one[alive], two[alive], atol=1e-4)


def test_it_senses_the_hunter_the_teacher_flees():
    w = eco.new([600], [eco.BIOMES["mountain"]])
    w.creature[:] = 0
    w.creature[0, 0] = (1, eco.SMALL, 400, 1, 1.0, 0, eco.GRAZE)
    w.creature[0, 1] = (1, eco.HUNTER, 440, -1, 0.3, 0, eco.GRAZE)
    se = ecomodel.sense(ecomodel.State.of(w, np.zeros(1, int)))
    assert se.eats[0, 1, 0] and not se.eats[0, 0, 1]
    w.creature[0, 0, eco.MODE] = eco.CAUGHT
    se = ecomodel.sense(ecomodel.State.of(w, np.zeros(1, int)))
    assert se.meal[0, 1] > 0 and not se.alive[0, 0]


def test_a_step_keeps_the_state_in_its_ranges(world):
    m, w = model(world), copy.deepcopy(world)
    rng = np.random.default_rng(3)
    for _ in range(60):
        s = ecomodel.State.of(w, rng.integers(0, 5, 24))
        m.step(s, ecolearn.draws(rng, 24, "cpu")).write(w)
        w.t = w.t + 1
    assert ((w.column >= 0) & (w.column <= 4)).all()
    dead = w.creature[..., eco.ALIVE] == 0
    assert (w.creature[dead] == 0).all() and (w.creature[..., eco.ENERGY] <= 1).all()


def test_the_ring_weighs_its_draws_back_to_what_it_holds(world):
    ring, w = ecolearn.Ring(4000), copy.deepcopy(world)
    for _ in range(170):
        s = ecomodel.State.of(w, np.zeros(24, int))
        ring.add(s, ecoloss.Targets.of(w, eco.step(w, np.zeros(24, int))))
    assert ring.n == 4000
    share = ring.rare.mean()
    assert 0 < share < 0.2
    _, y, weight = ring.draw(np.random.default_rng(0), 20_000, 0.25)
    rare = ((y.fate > 0.5).flatten(1).any(1) | (y.come[..., 0] > 0).any(1)).float()
    assert rare.mean() > 0.24
    assert abs(float((rare * weight).mean()) - share) < 0.01


def test_a_rounded_layer_computes_in_integers_and_still_learns():
    torch.manual_seed(0)
    layer = ecomodel.Dense(6, 4)
    x = torch.rand(200, 6)
    layer.watching = True
    plain = layer(x)
    layer.watching, layer.rounding = False, True
    out = layer(x)
    unit = layer.top.clamp_min(layer.top.max() / 100) / 255
    assert torch.allclose(out / unit, torch.round(out / unit), atol=1e-3)
    row = layer.weight.detach().abs().amax(1, keepdim=True) / 127
    assert torch.allclose(
        layer.used_weight() / row, torch.round(layer.used_weight() / row), atol=1e-3
    )
    assert (out - plain).abs().max() < 0.05
    out.sum().backward()
    assert layer.weight.grad.abs().sum() > 0


def test_rounding_reaches_every_layer(world):
    m = model(world)
    layers = [a for a in m.modules() if isinstance(a, torch.nn.Linear | torch.nn.Conv1d)]
    m.rounded("rounding", True)
    assert layers and all(isinstance(a, ecomodel.Rounded) and a.rounding for a in layers)
