"""The keyboard's jobs as a person meets them, on a computer: the firmware's own C, a scripted model (fake_model.c),
a small word list, and a text field that behaves like one (typing replaces a selection, Backspace deletes it, Right
collapses it).
"""

from __future__ import annotations

import ctypes

import pytest

from makes_sense.firmware.host import PASS, SWALLOW, Desk, library
from makes_sense.student.hashed_guard import BUCKETS, GRAM
from makes_sense.student.hashed_guard import pack as pack_guard
from makes_sense.student.packed_words import pack as pack_words
from makes_sense.student.tables import HEADERS

WORDS = ["say", "hello", "see", "you", "soon", "my", "pin", "is", "word", "the", "ten", "tea", "done", "hi"]
QUIET_GUARD = {"buckets": BUCKETS, "gram": GRAM, "scale": 0.01, "bias": -5.0, "weights": [0] * BUCKETS}


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return library(tmp_path_factory.mktemp("keyboard"), "fake")


@pytest.fixture(scope="module")
def packed() -> tuple[bytes, bytes, bytes]:
    return b"", pack_words(WORDS), pack_guard(QUIET_GUARD, 0.5)


@pytest.fixture
def desk(lib, packed) -> Desk:
    return Desk(lib, *packed)


def test_generated_headers_are_fresh():
    for path, write in HEADERS.items():
        assert path.read_text() == write(), f"{path.name} is stale: run python -m makes_sense.student.tables"


def test_a_pause_shows_the_suggestion_selected_and_tab_accepts_it(desk, lib):
    desk.type("say hel")
    desk.settle()
    assert desk.text == "say hello" and desk.selection == 2 and lib.kb_showing()
    assert desk.key("tab") == SWALLOW
    assert desk.text == "say hello" and desk.selection == 0 and not lib.kb_showing()


def test_typing_over_a_suggestion_replaces_it(desk, lib):
    desk.type("say hel")
    desk.settle()
    desk.type("p")
    assert desk.text == "say help" and not lib.kb_showing()


def test_backspace_removes_only_the_suggestion(desk):
    desk.type("say hel")
    desk.settle()
    desk.key("backspace")
    assert desk.text == "say hel"


def test_no_suggestion_when_the_model_is_unsure_or_a_sentence_starts(desk):
    desk.type("say goo")
    desk.settle()
    assert desk.text == "say goo"
    desk.key("enter")
    desk.type("Done. ")
    desk.settle()
    assert desk.text.endswith("Done. ")


def test_a_cursor_key_makes_the_text_unknown_until_enter(desk, lib):
    desk.type("say ")
    desk.key("other")
    desk.type("hel")
    desk.settle()
    assert desk.text == "say hel" and not lib.kb_showing()
    desk.key("enter")
    desk.type("hel")
    desk.settle()
    assert desk.text.endswith("hello")


def test_enter_holds_a_secret_once_and_a_second_enter_sends_it(desk, lib):
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW and lib.kb_holding() and "\n" not in desk.text
    assert desk.key("enter") == PASS and desk.text.endswith("4821\n")
    desk.type("see you soon")
    assert desk.key("enter") == PASS


def test_enter_holds_what_the_classifier_scores_high(lib, packed):
    hostile = dict(QUIET_GUARD, bias=5.0)
    desk = Desk(lib, packed[0], packed[1], pack_guard(hostile, 0.9))
    desk.type("see you soon")
    assert desk.key("enter") == SWALLOW and lib.kb_holding()


def test_enter_removes_a_shown_suggestion_first(desk):
    desk.type("say hel")
    desk.settle()
    desk.key("enter")
    assert desk.text == "say hel\n"


def test_long_lines_keep_working_past_the_window(desk):
    desk.type("word " * 30 + "hel")
    desk.settle()
    assert desk.text.endswith("hello")


def test_lines_longer_than_the_memory_keep_their_end(desk):
    desk.type("word " * 120 + "hel")
    desk.settle()
    assert desk.text.endswith("hello")


def test_backspace_on_a_suggestion_keeps_the_line_the_keyboard_knows(desk, lib):
    desk.type("say hel")
    desk.settle()
    desk.key("backspace")  # removes the suggestion
    desk.settle()  # nothing was deleted from the line, so the same suggestion comes back
    assert desk.text == "say hello" and lib.kb_showing()


def test_a_cursor_key_removes_a_shown_suggestion(desk):
    desk.type("say hel")
    desk.settle()
    desk.key("other")
    assert desk.text == "say hel"


def test_a_slip_is_fixed_when_its_word_ends(desk):
    desk.type("say teh ")
    assert desk.text == "say the "


def test_a_fix_keeps_the_typed_capitals(desk):
    desk.type("Teh ")
    assert desk.text == "The "
    desk.key("enter")
    desk.type("TEH ")
    assert desk.text.endswith("\nTHE ")


def test_listed_words_and_words_with_other_characters_are_left_alone(desk):
    desk.type("say ten tea teh's teh. ")
    assert desk.text == "say ten tea teh's teh. "


def test_a_key_before_the_fix_is_decided_stops_it(desk):
    desk.type("say teh x", settle=False)
    desk.settle()
    assert desk.text.startswith("say teh x")


def test_after_a_fix_the_keyboard_reads_the_fixed_word(desk, lib):
    desk.type("say teh ")
    desk.key("backspace")
    desk.settle()
    letters = (ctypes.c_float * 26)()
    lib.kb_light(letters)
    assert letters[ord("e") - ord("a")] < 0.01  # the scripted model expects a space after "the", an "e" after "teh"
