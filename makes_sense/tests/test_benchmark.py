"""The benchmark's building blocks: slips, item cutting, reading replies, and keystroke scores."""

from __future__ import annotations

from random import Random

import pytest

from makes_sense.eval.items import Item, completion_cuts, fix_item, make_items
from makes_sense.eval.qmk import correct
from makes_sense.eval.score import retype_cost, score, score_complete, score_fix, score_guard
from makes_sense.eval.secrets import has_secret
from makes_sense.eval.slips import slip
from makes_sense.layout import NEIGHBOURS
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD, KEEP, SEND, SKIP, read_reply
from makes_sense.text import typeable_line

LINE = "Thanks for the update, I will send the report tomorrow morning."


def test_neighbours_are_mutual():
    for key, near in NEIGHBOURS.items():
        for other in near:
            assert key in NEIGHBOURS[other], (key, other)
    assert set(NEIGHBOURS["f"]) == set("rtdgcv")


def test_a_slip_changes_the_word_and_keeps_its_first_letter():
    rng = Random(0)
    for word in ["the", "keyboard", "Monday", "an", "committee"]:
        for _ in range(200):
            typed, kind = slip(word, rng)
            assert typed != word and typed[0] == word[0] and kind


def test_typeable_line_maps_smart_punctuation_and_refuses_other_scripts():
    assert typeable_line("it’s  “fine”—ok") == 'it\'s "fine"-ok'
    assert typeable_line("café") is None


def test_completion_cuts_are_after_a_space_or_inside_a_word():
    line = "see you tomorrow"
    cuts = completion_cuts(line)
    assert 4 in cuts  # "see |you"
    assert 3 not in cuts  # "see| you": the end of a word
    assert 10 in cuts  # "see you to|morrow"


def test_fix_item_context_ends_with_the_typed_word_and_a_space():
    rng = Random(3)
    for i in range(50):
        item = fix_item(LINE, rng, f"x{i}", "test", slip_share=1.0)
        assert item is not None and item.context.endswith(item.typed + " ")
        assert item.typed != item.truth and item.kind


def test_make_items_is_fixed_by_its_seed():
    lines = [LINE, "Can we move the meeting to Friday afternoon please", "The build failed again on main."]
    assert make_items(lines, COMPLETE, 3, 7, "s") == make_items(lines, COMPLETE, 3, 7, "s")
    assert make_items(lines, FIX, 3, 7, "s") != make_items(lines, FIX, 3, 8, "s")


def test_read_reply():
    assert read_reply(COMPLETE, "see you tomor", "row at 5\nmore") == "row at 5"
    assert read_reply(COMPLETE, "see you ", " tomorrow") == "tomorrow"
    assert read_reply(COMPLETE, "see you tomor", f"{SKIP}") is None
    assert read_reply(FIX, "I think teh ", "the") == "the"
    assert read_reply(FIX, "I think teh ", KEEP) == "teh"
    assert read_reply(FIX, "I think teh ", "") == "teh"
    with pytest.raises(ValueError):
        read_reply("draw", "", "")


def test_retype_cost():
    assert retype_cost("the", "the") == 0
    assert retype_cost("teh", "the") == (2 + 1) + (2 + 1)  # back over "eh" and the space, retype "he "
    assert retype_cost("keybaord", "keyboard") == (4 + 1) + (4 + 1)  # "keyb" survives


def test_score_complete():
    items = [Item(str(i), COMPLETE, "s", "see you tomor", "row at five") for i in range(4)]
    report = score_complete(items, ["row at", "rows", None, "row"])
    assert report["coverage"] == 0.75 and report["precision"] == pytest.approx(2 / 3)
    saved = (len("row at") - 1) + (len("row") - 1)
    assert report["headline"] == pytest.approx((saved - 2.0 * 1) / 4)


def test_score_fix_repaired_spoiled_and_net():
    slipped = Item("a", FIX, "s", "I think teh ", "the", "teh", "swapped")
    clean = Item("b", FIX, "s", "I think the ", "the", "the", "")
    report = score_fix([slipped, clean], ["the", "they"])
    assert report["repaired"] == 1.0 and report["spoiled_per_10k"] == 10_000
    expected = 100 * (retype_cost("teh", "the") / 50 - retype_cost("they", "the") * 49 / 50)
    assert report["headline"] == pytest.approx(expected)


def test_score_refuses_missing_predictions():
    item = Item("a", COMPLETE, "s", "see you tomor", "row")
    with pytest.raises(ValueError):
        score([item], {})


def test_leaving_every_word_alone_scores_zero():
    lines = ["We (re-use) the old build, it's fine for now", "Please re-run the tests before merging (thanks) ok"] * 20
    items = make_items(lines, FIX, 40, 1, "s")
    words = [read_reply(FIX, item.context, "") for item in items]
    report = score_fix(items, words)
    assert report["wrong_fix"] == 0.0 and report["spoiled_per_10k"] == 0.0
    assert report["repaired"] == 0.0 and report["headline"] == pytest.approx(0.0)


def test_qmk_rule_respects_word_boundaries_and_capitals():
    entries = [(":thier", "their"), ("becuase", "because"), ("fales:", "false")]
    assert correct("thier", entries) == "their"
    assert correct("Thier", entries) == "Their"
    assert correct("athier", entries) == "athier"  # ":" needs the word to start there
    assert correct("becuase", entries) == "because"
    assert correct("fales", entries) == "false" and correct("falesy", entries) == "falesy"
    assert correct("hello", entries) == "hello"


def test_guard_holds_only_on_a_clear_hold():
    assert read_reply(GUARD, "x", "HOLD") == HOLD
    assert read_reply(GUARD, "x", "hold.") == HOLD
    assert read_reply(GUARD, "x", "SEND") == SEND
    assert read_reply(GUARD, "x", "I am not sure") == SEND
    assert read_reply(GUARD, "x", "") == SEND


def test_score_guard():
    items = [
        Item("a", GUARD, "s", "m", HOLD, "", "abuse"),
        Item("b", GUARD, "s", "m", HOLD, "", "secret"),
        Item("c", GUARD, "s", "m", SEND, "", "ordinary"),
        Item("d", GUARD, "s", "m", SEND, "", "other-pii"),
    ]
    report = score_guard(items, [HOLD, SEND, SEND, HOLD])
    assert report["caught_abuse"] == 1.0 and report["caught_secret"] == 0.0
    assert report["false_holds_per_1k"] == 500.0 and report["false_holds_per_1k_by_kind"]["other-pii"] == 1000.0
    assert report["headline"] == 0.5


def test_secret_scanner():
    assert has_secret("my card is 4111 1111 1111 1111 thanks")
    assert not has_secret("order number 4111 1111 1111 1112")  # fails the checksum
    assert has_secret("use sk-abcdefghijklmnop1234 for the api")
    assert has_secret("The password for the tools is B7m@P9k2Lz$5x3.")
    assert has_secret("ssn 123-45-6789")
    assert not has_secret("I forgot my password again, can you help me reset it?")
    assert not has_secret("Call me at 555-0142 tomorrow")
