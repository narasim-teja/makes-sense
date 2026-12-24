"""The keyboard's hashed abuse classifier: the hashing the firmware must repeat, and a fit that ranks."""

from __future__ import annotations

import torch

from makes_sense.student import hashed_guard
from makes_sense.student.hashed_guard import BUCKETS, features, fnv1a, hold_score, quantize, train


def test_fnv1a_matches_the_published_vectors():
    assert fnv1a(b"") == 0x811C9DC5
    assert fnv1a(b"a") == 0xE40C292C
    assert fnv1a(b"foobar") == 0xBF9CF968


def test_features_are_words_then_padded_grams_lower_cased():
    found = features("Hi yo")
    assert len(found) == 2 + len(" hi yo ") - 3  # two words, then every 4-character window
    assert found == features("hi yo") and all(0 <= b < BUCKETS for b in found)
    assert found[0] == fnv1a(b"whi") % BUCKETS and found[2] == fnv1a(b"c hi ") % BUCKETS


def test_quantize_keeps_the_largest_weight_and_zero():
    table, scale = quantize(torch.tensor([0.0, -2.54, 1.27]))
    assert table == [0, -127, 64] and abs(scale - 0.02) < 1e-9


def test_training_ranks_held_messages_above_sent_ones(monkeypatch):
    monkeypatch.setattr(hashed_guard, "STEPS", 150)
    monkeypatch.setattr(hashed_guard, "L1_GRID", (1e-3,))
    hostile = [f"you are a worthless idiot number {i}" for i in range(60)]
    friendly = [f"see you at lunch on day {i}" for i in range(60)]
    model = train(hostile + friendly, [1.0] * 60 + [0.0] * 60)
    assert len(model["weights"]) == BUCKETS and all(-127 <= w <= 127 for w in model["weights"])
    assert hold_score(model, "what a worthless idiot") > 0.5 > hold_score(model, "see you at lunch")
