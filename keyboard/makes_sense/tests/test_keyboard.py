"""The keyboard's jobs as a person meets them, on a computer: the firmware's own C, a scripted model (fake_model.c),
a small word list, and a text field that behaves like one (typing replaces a selection, Backspace deletes it, Right
collapses it).
"""

from __future__ import annotations

import ctypes

import pytest

from makes_sense.firmware.host import GHOST_TEXT, OFF, PASS, SWALLOW, TAB_ONLY, Desk, library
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


def test_no_suggestion_where_a_sentence_starts(desk):
    desk.type("Done, ")  # the scripted model is as sure of "hello" after ", " as after ". "
    desk.settle()
    assert desk.text == "Done, hello"
    desk.key("enter")
    desk.type("Done. ")
    desk.settle()
    assert desk.text.endswith("Done. ")


def test_the_word_in_progress_is_finished_as_the_one_listed_word_that_starts_like_it(desk, lib):
    desk.type("see you so")  # the model leans to "e" at 0.6; only "soon" is listed after "so"
    desk.settle()
    assert desk.text == "see you soon" and desk.selection == 2 and lib.kb_showing()


def test_no_suggestion_when_no_listed_word_starts_like_the_word_in_progress(desk):
    desk.type("say xt")  # after "t" the model is sure of "he ", but no listed word starts with "xt"
    desk.settle()
    assert desk.text == "say xt"


def test_after_a_cursor_key_the_keyboard_waits_for_a_space_and_reads_on_from_there(desk, lib):
    desk.type("say ")
    desk.key("other")
    desk.type("hel")
    desk.settle()
    assert desk.text == "say hel" and not lib.kb_showing()  # the cursor may sit inside a word it never saw
    desk.type(" say hel")
    desk.settle()
    assert desk.text == "say hel say hello" and lib.kb_showing()


def test_after_a_cursor_key_a_word_is_fixed_once_the_model_has_read_a_word_before_it(desk):
    desk.key("other")
    desk.type("teh teh teh ")
    # The first may end a word the keyboard never saw, so it is never fixed, but it starts the model's window as
    # context: the second is scored after it.
    assert desk.text == "teh the the "


def test_a_double_space_after_a_cursor_key_does_not_start_the_window_on_a_space(desk):
    desk.key("other")
    desk.type("  teh ")
    assert desk.text == "  teh "


def test_a_word_typed_after_a_cursor_key_and_then_deleted_is_not_kept_as_context(desk):
    desk.key("other")
    desk.type("tha")
    desk.key("backspace")
    desk.type("e teh ")
    assert desk.text == "the teh "  # nothing before the first word the model reads, so it scores nothing


def test_backspace_past_the_start_of_a_moved_line_makes_it_unknown_again(desk, lib):
    desk.key("other")
    desk.type("x hel")
    for _ in range(4):
        desk.key("backspace")
    desk.type("hel")
    desk.settle()
    assert not lib.kb_showing()


def test_the_keyboard_typing_enter_itself_starts_a_known_line(desk, lib):
    desk.key("other")
    lib.kb_new_line()
    desk.type("hel")
    desk.settle()
    assert desk.text == "hello" and lib.kb_showing()


def test_enter_holds_a_secret_once_and_a_second_enter_sends_it(desk, lib):
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW and lib.kb_holding() and "\n" not in desk.text
    assert desk.key("enter") == PASS and desk.text.endswith("4821\n")
    desk.type("see you soon")
    assert desk.key("enter") == PASS


def test_enter_holds_a_secret_on_a_line_the_keyboard_did_not_see_start(desk):
    desk.key("other")
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW


def test_a_secret_typed_before_a_cursor_key_still_holds_enter_until_it_is_sent(desk):
    desk.type("my pin is 4821")
    desk.key("other")
    desk.type(" see you")
    assert desk.key("enter") == SWALLOW
    assert desk.key("enter") == PASS
    desk.type("see you soon")
    assert desk.key("enter") == PASS


@pytest.mark.parametrize(
    ("before", "after"),
    [("", "pin 4821"), ("", "4111 1111 1111 1111"), ("my pin is ", "4821")],
    ids=["name-then-value-after-a-move", "card-after-a-move", "split-by-a-move"],
)
def test_enter_holds_a_secret_that_a_cursor_key_or_the_space_after_it_splits(desk, before, after):
    desk.type(before)
    desk.key("other")
    desk.type(after)
    assert desk.key("enter") == SWALLOW


def test_backspace_after_a_cursor_key_cannot_take_back_what_was_typed_before_it(desk):
    desk.type("my pin is 4821")
    desk.key("other")
    for _ in range(14):
        desk.key("backspace")
    desk.type("hello")
    assert desk.key("enter") == SWALLOW  # the guard cannot tell what those deleted, so it keeps the secret


def test_backspace_takes_back_a_secret_typed_since_the_last_cursor_key(desk):
    desk.key("other")
    desk.type("my pin is 4821")
    for _ in range(4):
        desk.key("backspace")
    assert desk.key("enter") == PASS


def test_the_keyboard_typing_enter_itself_starts_a_new_message(desk, lib):
    desk.type("my pin is 4821")
    lib.kb_new_line()
    assert desk.key("enter") == PASS


def test_a_secret_in_the_half_of_a_long_message_it_lets_go_still_holds_enter(desk):
    desk.type("my pin is 4821 " + "word " * 110, settle=False)
    assert desk.key("enter") == SWALLOW


def test_a_hold_ends_after_a_while_or_at_the_next_key(desk):
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW
    desk.settle(5000)
    assert desk.key("enter") == SWALLOW  # too late to mean "send it anyway"
    desk.type("5")
    assert desk.key("enter") == SWALLOW


def test_nothing_is_suggested_while_a_message_is_held(desk, lib):
    desk.type("my pin is 4821 say hel")
    assert desk.key("enter") == SWALLOW
    desk.settle()
    assert lib.kb_holding() and desk.text == "my pin is 4821 say hel"


def test_the_guard_reads_the_message_as_a_fix_left_it(desk):
    desk.type("teh pin is teh ")
    for _ in range(4):
        desk.key("backspace")
    desk.type("4821")
    assert desk.text == "the pin is 4821" and desk.key("enter") == SWALLOW


def test_a_modified_enter_is_guarded_but_does_not_start_a_new_line_or_message(desk, lib):
    desk.type("my pin is 4821")
    assert desk.key("enter_modified") == SWALLOW
    assert desk.key("enter_modified") == PASS  # sent anyway, or not sent at all: the keyboard cannot tell
    desk.type("hel")
    desk.settle()
    assert desk.text.endswith("4821hel") and not lib.kb_showing()  # the line is unknown until the next space
    assert desk.key("enter") == SWALLOW  # the message may still be on screen


def test_turning_the_keyboard_off_forgets_a_secret(desk, lib):
    desk.type("my pin is 4821")
    lib.kb_set_mode(OFF)
    lib.kb_set_mode(GHOST_TEXT)
    assert desk.key("enter") == PASS


def test_nothing_typed_while_the_keyboard_is_off_is_read(desk, lib):
    lib.kb_set_mode(OFF)
    desk.type("my pin is 4821")
    lib.kb_set_mode(GHOST_TEXT)
    assert desk.key("enter") == PASS


def test_tab_only_types_nothing_until_tab_types_the_suggestion(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    assert desk.text == "say hel" and not lib.kb_showing() and lib.kb_offering()
    assert desk.key("tab") == SWALLOW
    assert desk.text == "say hello" and not lib.kb_offering()
    desk.type(" the")  # the keyboard read the suggestion as typed: "the" after it is not fixed or broken
    assert desk.text == "say hello the"


def test_tab_only_backspace_right_after_an_accept_takes_all_of_it_back(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    desk.key("tab")
    assert desk.key("backspace") == SWALLOW and desk.text == "say hel"
    desk.settle()
    assert not lib.kb_offering() and desk.key("tab") == PASS and desk.text == "say hel\t"  # not offered again
    desk.key("backspace")
    desk.type("p")
    assert desk.text == "say help"


def test_tab_only_backspace_after_a_held_enter_deletes_one_character(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("my pin is 4821 hel")
    desk.settle()
    desk.key("tab")
    assert desk.key("enter") == SWALLOW
    assert desk.key("backspace") == PASS and desk.text == "my pin is 4821 hell"


def test_tab_only_tab_right_after_an_accept_goes_to_the_computer(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    desk.key("tab")
    assert desk.key("tab") == PASS and desk.text == "say hello\t"


def test_backspace_long_after_an_accept_or_in_ghost_text_deletes_one_character(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    desk.key("tab")
    desk.settle(2000)
    assert desk.key("backspace") == PASS and desk.text == "say hell"
    lib.kb_set_mode(GHOST_TEXT)
    desk.key("enter")
    desk.type("say hel")
    desk.settle()
    desk.key("tab")
    assert desk.key("backspace") == PASS and desk.text == "say hell\nsay hell"


def test_tab_only_passes_tab_when_nothing_is_offered(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say goo")
    desk.settle()
    assert not lib.kb_offering() and desk.key("tab") == PASS and desk.text == "say goo\t"


@pytest.mark.parametrize(("key", "text"), [("backspace", "say he"), ("other", "say hel"), ("enter", "say hel\n")])
def test_tab_only_drops_a_waiting_suggestion_at_any_other_key(desk, lib, key, text):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    desk.key(key)
    assert desk.text == text and not lib.kb_offering()


def test_tab_only_drops_a_waiting_suggestion_when_a_letter_is_typed(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say hel")
    desk.settle()
    desk.type("p")
    assert desk.text == "say help" and not lib.kb_offering()


def test_tab_only_still_fixes_and_guards(desk, lib):
    lib.kb_set_mode(TAB_ONLY)
    desk.type("say thw ")
    desk.settle()
    assert desk.text == "say the "
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW


def test_changing_mode_removes_a_suggestion_on_screen(desk, lib):
    desk.type("say hel")
    desk.settle()
    assert desk.selected == "lo"
    lib.kb_set_mode(TAB_ONLY)
    desk.settle(0)
    assert desk.text == "say hel" and lib.kb_mode() == TAB_ONLY and lib.kb_offering()  # it waits for Tab instead
    assert desk.key("tab") == SWALLOW and desk.text == "say hello"


def test_turning_the_keyboard_off_lets_go_of_a_held_message(desk, lib):
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW and lib.kb_holding()
    lib.kb_set_mode(OFF)
    lib.kb_set_mode(GHOST_TEXT)
    assert not lib.kb_holding()


def test_enter_holds_what_the_classifier_scores_high(lib, packed):
    hostile = dict(QUIET_GUARD, bias=5.0)
    desk = Desk(lib, packed[0], packed[1], pack_guard(hostile, 0.9))
    desk.type("see you soon")
    assert desk.key("enter") == SWALLOW and lib.kb_holding()


def test_the_classifier_reads_the_whole_message_across_a_cursor_key(lib, packed):
    hostile = dict(QUIET_GUARD, bias=5.0)
    desk = Desk(lib, packed[0], packed[1], pack_guard(hostile, 0.9))
    desk.type("see")
    desk.key("other")
    desk.type("you soon")
    assert desk.key("enter") == SWALLOW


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


@pytest.mark.parametrize("calls", [1, 2, 3])
def test_keys_that_come_in_the_middle_of_a_model_step_leave_the_keyboard_as_if_it_had_waited(desk, lib, calls):
    # A step is taken in pieces (four calls of kb_work in the scripted model), so with fewer calls between keys every
    # key lands in the middle of reading the one before it. Once the keyboard catches up it must hold all of "hel".
    desk.type("say ")
    for c in "hel":
        desk.now += 120
        lib.desk_char(c.encode(), desk.now)
        lib.desk_work(desk.now, calls)
    desk.settle(0)
    letter, chance = (ctypes.c_uint8 * 3)(), (ctypes.c_float * 3)()
    assert lib.kb_light_top(letter, chance) and letter[0] == ord("l") - ord("a")  # "hel" -> l; a lost letter -> e


def test_a_pause_before_the_space_does_not_change_the_fix(lib, packed):
    # The fix is decided while the word is typed. The pause then looks up the listed words that start with "teh", in
    # the buffer the fix's candidates were in: the decision must not read them.
    words = pack_words(["say", "the", "tehran", "tehrans"])
    desk = Desk(lib, packed[0], words, packed[2])
    desk.type("say teh")
    desk.settle()
    desk.type(" ")
    assert desk.text == "say the "


def test_a_fix_decided_ahead_lands_before_the_next_key(desk):
    desk.type("say teh")
    desk.settle(0)
    desk.type(" x", settle=False)
    assert desk.text == "say the x"


def test_a_fix_decided_ahead_is_dropped_when_the_word_changes(desk):
    desk.type("say teh")
    desk.settle(0)
    desk.key("backspace")
    desk.key("backspace")
    desk.type("ea ", settle=False)
    desk.settle(0)
    assert desk.text == "say tea "


@pytest.mark.parametrize("typed", ["say teh< ", "say teh<> ", "say <teh> "])
def test_an_angle_bracket_ends_a_fix_decided_ahead(desk, typed):
    desk.type(typed)  # the model never reads "<" and ">", but the word on screen is not "teh" any more
    assert desk.text == typed


@pytest.mark.parametrize("before", range(505, 513))
def test_a_slip_is_fixed_where_the_line_memory_runs_out(desk, before):
    desk.type(("word " * 110)[: before - 1] + " ", settle=False)
    desk.settle(0)
    desk.type("teh say hel")
    desk.settle()
    assert desk.text.endswith(" the say hello")


def test_opening_the_keyboard_again_forgets_a_fix_that_waits(lib, packed):
    Desk(lib, *packed).type("say teh")
    lib.kb_key_char(b" ", 10_000)  # its fix is decided, and waits for the space to reach the screen
    desk = Desk(lib, *packed)
    desk.type("hi")
    assert desk.text == "hi"


def test_after_a_fix_the_keyboard_reads_the_fixed_word(desk, lib):
    desk.type("say teh ")
    desk.key("backspace")
    desk.settle()
    letters = (ctypes.c_float * 26)()
    lib.kb_light(letters)
    assert letters[ord("e") - ord("a")] < 0.01  # the scripted model expects a space after "the", an "e" after "teh"


def test_the_backlight_names_the_likeliest_letters_first(desk, lib):
    letter, chance = (ctypes.c_uint8 * 3)(), (ctypes.c_float * 3)()
    assert lib.kb_light_top(letter, chance) == 0  # nothing read yet
    desk.type("say t")
    desk.settle()
    assert lib.kb_light_top(letter, chance) == 3
    assert chr(ord("a") + letter[0]) == "h" and chance[0] > 0.8 > chance[1] >= chance[2]
