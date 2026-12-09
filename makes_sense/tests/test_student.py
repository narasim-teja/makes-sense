"""The student's rows, edits and capitals: the parts that run without a model."""

from __future__ import annotations

from makes_sense.student.edits import one_edit, swaps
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
