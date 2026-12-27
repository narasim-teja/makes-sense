"""The integer arithmetic (tiles.integer) against the real numbers it stands for."""

import math

import numpy as np
import torch

from tiles import integer
from tiles.integer import LQ, ONE


def test_a_requantised_output_is_the_real_one_within_two_units():
    rng = np.random.default_rng(0)
    n, bound = 40, 2_000_000
    mult, bias = 10 ** rng.uniform(-5, -1, n), rng.uniform(-50, 50, n)
    rq = integer.Requant.fit(mult, bias, np.full(n, bound), -(10**5), 10**5)
    acc = torch.as_tensor(rng.integers(-bound, bound, (500, n)))
    want = np.clip(acc.numpy() * mult + bias, rq.lo, rq.hi)
    assert (np.abs(rq(acc).numpy() - want) <= 2 + 1e-4 * np.abs(want)).all()


def test_no_requantisation_leaves_32_bits():
    rng = np.random.default_rng(1)
    n = 60
    rq = integer.Requant.fit(
        10 ** rng.uniform(-6, 1, n), rng.uniform(-100, 100, n), np.full(n, 2**30), *integer.WIDE
    )
    assert ((rq.m << rq.sat) + np.abs(rq.b) + 2**rq.shift < 2**31).all()


def test_a_wide_layer_in_byte_planes_is_the_layer_whole():
    rng = np.random.default_rng(2)
    w, b = rng.normal(0, 1, (8, 30)), rng.normal(0, 1, 8)
    x = torch.as_tensor(rng.integers(-ONE, ONE, (100, 30)))
    g = integer.Group.of(x, 1 / ONE, 1)
    layer = integer._first(w, b, g, 2.0**-LQ, integer.WIDE, wide=True)
    assert layer.split
    want = (x.numpy() / ONE) @ w.T + b
    assert np.abs(layer(x).numpy() / 2**LQ - want).max() < 5e-3


def test_logs_are_logs():
    u = torch.as_tensor([1, 2, 3, 1000, ONE // 3, ONE - 1, ONE])
    want = np.log(u.numpy() / ONE)
    assert np.abs(integer.ilog(u).numpy() / 2**LQ - want).max() < 1e-4
    assert integer.ilog(torch.tensor([0])).item() == -integer.BOUND


def test_a_class_is_drawn_as_often_as_its_probability_says():
    """Down to a rare one: the draws are a grid, so the counts are the thresholds themselves."""
    p = np.array([0.6, 0.3, 0.0999, 0.0001])
    z = torch.as_tensor(np.round(np.log(p) * 2**LQ).astype(np.int64))
    u = torch.arange(0, ONE, 97)
    drawn = np.bincount(integer.decide(z.expand(len(u), -1), u).numpy(), minlength=4) / len(u)
    assert (np.abs(drawn - p) < 1e-4 + 0.01 * p).all()
    assert abs(drawn[3] / p[3] - 1) < 0.05


def test_a_draw_picks_the_first_class_whose_share_reaches_it():
    z = torch.as_tensor([[0, round(math.log(3) * 2**LQ)]] * 2)
    assert integer.decide(z, torch.tensor([ONE // 5, ONE // 3])).tolist() == [0, 1]
