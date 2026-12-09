"""The student's rows, edits and capitals: the parts that run without a model."""

from __future__ import annotations

import math

import pytest

from makes_sense.student.edits import (
    DOUBLED,
    EXTRA_FAR,
    EXTRA_NEAR,
    FAR_KEY,
    MISSING,
    NEAR_KEY,
    SWAPPED,
    edit_kind,
    one_edit,
    swaps,
)
from makes_sense.student.predict import choose_completion, choose_fix
from makes_sense.student.rows import complete_row, fix_row, guard_row, lm_row
from makes_sense.student.symbols import BOS, CONTEXT, NOTHING, SYMBOLS


def test_alphabet_has_43_symbols_and_no_duplicates():
    assert len(SYMBOLS) == 43 == len(set(SYMBOLS))


def test_rows_fit_the_window_and_end_with_their_answer():
    long_line = "word " * 40
    rows = [
        complete_row(long_line + "tomor", "row at"),
        complete_row("see you ", None),
        fix_row(long_line + "teh ", "teh", "the"),
        fix_row("I think the ", "the", "the"),
        guard_row(long_line + "my pin is 1234", True),
        lm_row(long_line),
    ]
    for row in rows:
        assert len(row) <= CONTEXT - 1 + 6  # control symbols are one token each but several characters
    assert rows[0].endswith("<c>row at") and rows[1].endswith("<c>" + NOTHING)
    assert rows[2].endswith("teh <f>the") and rows[3].endswith("<f>" + NOTHING)
    assert rows[4].endswith("<g><h>") and lm_row("short line").startswith(BOS)


def test_rows_drop_anything_that_reads_as_a_control_symbol():
    assert "<c>" not in complete_row("type <c> here", None)[:-6]


def test_edits():
    assert "the" in swaps("teh") and "the" in one_edit("teh")
    assert "keyboard" in one_edit("keybaord") and "teh" not in one_edit("teh")


def test_edit_kind_names_the_slip_a_finger_makes():
    assert edit_kind("the", "thw") == NEAR_KEY  # w sits beside e
    assert edit_kind("the", "thp") == FAR_KEY
    assert edit_kind("the", "teh") == SWAPPED
    assert edit_kind("there", "thre") == MISSING
    assert edit_kind("the", "thhe") == DOUBLED
    assert edit_kind("the", "thwe") == EXTRA_NEAR
    assert edit_kind("the", "thpe") == EXTRA_FAR
    with pytest.raises(ValueError):
        edit_kind("the", "tax")


def test_choose_fix_keeps_a_word_unless_the_slip_outweighs_the_prior():
    # The model likes "then" 8x more than the typed "thwn": with a slip rate of 1/10 and five likely kinds, a near-key
    # slip has prior odds of 0.1/5 against 0.9 to keep, so 8x evidence is not enough; 1000x is.
    rule = {"slip_rate": 0.1, "sure": 0.8}
    weak, strong = [math.log(1.0), math.log(8.0)], [math.log(1.0), math.log(1000.0)]
    assert choose_fix("thwn", ["then"], weak, **rule) == "thwn"
    assert choose_fix("Thwn", ["then"], strong, **rule) == "Then"
    assert choose_fix("thwn", ["then"], strong, slip_rate=0.1, sure=1.0) == "thwn"  # never sure enough
    # A far-key slip needs more evidence than a near one: the same odds fix "thwn" but not "thpn".
    assert choose_fix("thpn", ["then"], [math.log(1.0), math.log(300.0)], **rule) == "thpn"
    assert choose_fix("thwn", ["then"], [math.log(1.0), math.log(300.0)], **rule) == "then"


def test_choose_completion_offers_the_best_expected_prefix():
    steps = [("w", 0.9, False), ("wor", 0.8, False), ("world", 0.7, True), ("world peace", 0.1, True)]
    assert choose_completion(steps) == "world"  # 0.7 * 4 - 0.3 * 2 = 2.2 beats 0.8 * 2 - 0.2 * 2 = 1.2
    assert choose_completion(steps, min_gain=3.0) is None
    assert choose_completion([("wor", 0.9, False), ("worl", 0.3, False)], whole_words=True) is None
