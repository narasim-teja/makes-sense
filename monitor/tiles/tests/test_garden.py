"""The land (tiles.garden): its ground from a seed, the lake's edge, and the hash every draw comes from."""

import numpy as np

from tiles import garden


def test_a_seed_is_a_land_of_its_own():
    a, b = garden.ground(5), garden.ground(6)
    assert a.shape == (garden.COLS,) and (a == garden.ground(5)).all() and (a != b).any()


def test_ground_under_the_lakes_surface_is_lake():
    """y runs down the screen: ground with the larger number lies lower."""
    water = 400.0
    ground = water + np.array([-1, 0, garden.SHORE, garden.SHORE + 1, garden.DROWN + 1])
    assert garden.under_lake(ground, water).tolist() == [False, False, False, True, True]
    assert garden.under_lake(ground, water, garden.DROWN).tolist() == [False] * 4 + [True]


def test_the_hash_is_the_c_s():
    """In plain integers as c/hash3.h has it (u32 arithmetic)."""

    def c(*words):
        x = sum(w * k for w, k in zip(words, (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D), strict=True))
        x &= 0xFFFFFFFF
        x ^= x >> 16
        x = x * 0x7FEB352D & 0xFFFFFFFF
        x ^= x >> 15
        x = x * 0x846CA68B & 0xFFFFFFFF
        return x ^ x >> 16

    words = np.random.default_rng(0).integers(0, 2**32, (200, 3))
    assert garden.hash3(*words.T).tolist() == [c(*w) for w in words.tolist()]


def test_the_hashs_bits_are_even():
    x = garden.hash3(3, np.arange(500)[:, None], np.arange(300)) / 2**32
    assert 0 <= x.min() and x.max() < 1
    assert abs(x.mean() - 0.5) < 0.01 and abs(x.std() - 12**-0.5) < 0.01
