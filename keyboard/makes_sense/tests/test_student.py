"""The student's rows, edits and capitals: the parts that run without a model."""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest

from makes_sense import jsonl
from makes_sense.eval.items import Item, read_items
from makes_sense.student import inputs, predict, training
from makes_sense.student.arch import CONFIG, SIZES, config
from makes_sense.student.continuations import continuations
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
from makes_sense.student.light import (
    LETTERS,
    frequency_lighters,
    masked_lighter,
    partial_word,
    prefix_lighter,
    score_light,
)
from makes_sense.student.more_lines import take_chars
from makes_sense.student.predict import (
    FAR_ODDS,
    FIX_AT,
    LISTED_WORDS,
    MAX_LISTED,
    MIN_FIX_LETTERS,
    MIN_GAIN,
    SLIP_RATE,
    WHOLE_WORDS,
    Rules,
    choose_completion,
    choose_fix,
    listed_completions,
    word_in_progress,
)
from makes_sense.student.rows import (
    WINDOW_FULL,
    WINDOW_KEPT,
    complete_row,
    continuation_row,
    fix_row,
    guard_row,
    lm_row,
    lm_windows,
    typed_window,
)
from makes_sense.student.rows import main as rows_main
from makes_sense.student.symbols import BOS, CONTEXT, EOS, NOTHING, SYMBOLS
from makes_sense.student.training import StudentRun, train_student
from makes_sense.student.tune import shortest_kept
from makes_sense.student.wordlist import count, rank
from makes_sense.tasks import COMPLETE as COMPLETE_TASK


def test_chat_words_are_listed_first_however_rare_or_typo_like_they_are():
    counts = Counter({"the": 1_000_000, "word": 500, "omg": 400, "teh": 90, "thx": 80, "rare": 2})
    words, dropped = rank(counts, 5, ["thx", "omg"])
    assert words == ["thx", "omg", "the", "word", "rare"]
    assert dropped == ["teh"]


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


def test_continuations_take_the_offer_or_the_truth_cut_to_its_length():
    items = [
        Item("a", COMPLETE_TASK, "s", "see you tomor", "row at noon"),
        Item("b", COMPLETE_TASK, "s", "hello th", "ere friend"),
        Item("c", COMPLETE_TASK, "s", "silent ", "case"),
    ]
    offers = {"a": "row", "b": "<x>e", "c": None}
    assert continuations(items, offers, truth=False) == ["see you tomorrow", "hello thxe"]
    assert continuations(items, offers, truth=True) == ["see you tomorrow", "hello ther"]  # cut to "xe"'s length


def test_a_continuation_row_stays_open_and_keeps_the_end_of_a_long_line():
    long = "word " * 30 + "tomorrow"
    assert continuation_row("short").startswith(BOS) and not continuation_row("short").endswith(EOS)
    assert continuation_row(long).endswith("tomorrow") and len(continuation_row(long)) <= CONTEXT


def test_light_baselines_point_at_the_likely_letter():
    prefix = prefix_lighter(["the", "then", "this", "zoo"])
    probs = prefix("I said th")
    assert probs[LETTERS.index("e")] > probs[LETTERS.index("i")] > 0 and probs[LETTERS.index("z")] == 0
    assert partial_word("one tw") == "tw" and partial_word("one ") == ""
    unigram, bigram = frequency_lighters(["qu qu qu ab"])
    assert bigram("q")[LETTERS.index("u")] == max(bigram("q"))
    masked = masked_lighter(lambda c: [1.0] * 26, prefix)
    assert masked("th")[LETTERS.index("z")] == 0 and masked("xq") == [1.0] * 26  # no listed word: left alone


def test_light_score_counts_the_rank_of_the_typed_key():
    always_e = lambda c: [1.0 if ch == "e" else 0.1 if ch == "a" else 0.0 for ch in LETTERS]  # noqa: E731
    report = score_light(always_e, [("th", "e"), ("th", "a"), ("th", "z")])
    assert report["top1"] == pytest.approx(1 / 3) and report["top3"] == pytest.approx(2 / 3)


def test_the_typed_window_stays_put_until_a_word_starts_past_full():
    line = "the quick brown fox jumps over the lazy dog and then it sleeps all day in the warm sun"
    windows = [typed_window(line[:end], CONTEXT) for end in range(1, len(line) + 1)]
    assert windows[0] == BOS + "t"
    moved = [i for i in range(1, len(windows)) if not windows[i].startswith(windows[i - 1])]
    assert moved
    for i in moved:  # only where a word starts, once the window is full, and to a word's start
        assert line[i] == " " and len(windows[i - 1]) + 1 > WINDOW_FULL
        assert len(windows[i]) <= WINDOW_KEPT and line[: i + 1].endswith(" " + windows[i])


def test_the_typed_window_is_never_empty_after_a_word_longer_than_it_keeps():
    assert typed_window("x" * 60 + " ", CONTEXT) == "x" * (WINDOW_KEPT - 1) + " "


def test_windows_cover_the_whole_line_at_word_starts():
    line = " ".join(f"word{i}" for i in range(40))
    rows = lm_windows(line)
    assert rows[0].startswith(BOS) and rows[-1].endswith(EOS) and len(rows) > 1
    assert "".join(rows).removeprefix(BOS).removesuffix(EOS) == line
    assert all(len(row.removeprefix(BOS).removesuffix(EOS)) <= CONTEXT - 3 for row in rows)
    assert all(not row.startswith(" ") and row[:1] == "w" for row in rows[1:])  # each piece starts a word
    assert lm_windows("short line") == [lm_row("short line") + EOS]


def test_the_keyboards_size_is_the_first_of_the_curve():
    assert config("S0") == CONFIG
    widths = [SIZES[s][0] for s in SIZES]
    assert widths == sorted(widths) and all(w % SIZES[s][2] == 0 for s, w in zip(SIZES, widths, strict=True))


def test_rules_read_the_best_settings_of_a_tune_report(tmp_path):
    report = {
        "fix": [
            {"slip_rate": 0.05, "far_odds": 0.1, "fix_at": 0.7},
            {"slip_rate": 0.5, "far_odds": 1.0, "fix_at": 0.5},
        ],
        "complete": [{"min_gain": 0.25, "whole_words": True}, {"min_gain": 0.0, "whole_words": False}],
    }
    (tmp_path / "tune.json").write_text(json.dumps(report))
    assert Rules.read(tmp_path / "tune.json") == Rules(0.05, 0.1, 0.7, 0.25, True, False, 1)  # older reports
    report["complete"][0]["listed_words"] = True
    report["fix"][0]["min_fix_letters"] = 3
    (tmp_path / "tune.json").write_text(json.dumps(report))
    assert Rules.read(tmp_path / "tune.json") == Rules(0.05, 0.1, 0.7, 0.25, True, True, 3)


def test_the_shortest_fix_drops_short_candidates_with_their_scores():
    found = (["a", "an", "ant"], [-1.0, -2.0, -3.0, -4.0])
    assert shortest_kept(found, 2) == (["an", "ant"], [-1.0, -3.0, -4.0])
    assert shortest_kept(found, 1) == found and shortest_kept(found, 4) is None and shortest_kept(None, 2) is None
    assert Rules() == Rules(SLIP_RATE, FAR_ODDS, FIX_AT, MIN_GAIN, WHOLE_WORDS, LISTED_WORDS, MIN_FIX_LETTERS)


def test_the_word_in_progress_is_its_letters_and_apostrophes_in_lower_case():
    assert word_in_progress("see you Tomo") == "tomo"
    assert word_in_progress("it's the 5th") == "th" and word_in_progress("I don'") == "don'"
    assert word_in_progress("see you ") == "" and word_in_progress("") == ""
    assert word_in_progress("she said 'tomo") == "tomo" and word_in_progress("a List<Stri") == "liststri"


def test_listed_completions_are_the_words_that_start_alike_unless_too_many():
    words = sorted(["tomato", "tomorrow", "tomorrow's", "ton", "too", "today"])
    assert listed_completions(words, "tomo") == ["tomorrow", "tomorrow's"]
    assert listed_completions(words, "ton") == ["ton"] and listed_completions(words, "tz") == []
    many = sorted(f"ab{i:03d}" for i in range(MAX_LISTED + 1))
    assert listed_completions(many, "ab") is None and len(listed_completions(many[:-1], "ab")) == MAX_LISTED


def test_more_lines_are_trained_on_and_never_held_out(tmp_path):
    lines = [f"line number {i} of the student" for i in range(20)]
    more = [f"another line {i} from elsewhere" for i in range(5)]
    for name, rows in (("lines", lines), ("more", more)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps({"line": line}) + "\n" for line in rows))
    args = ["--student", "LM", "--lines", str(tmp_path / "lines.jsonl"), "--hold-out", "4"]
    rows_main([*args, "--out", str(tmp_path / "plain.jsonl")])
    rows_main([*args, "--more-lines", str(tmp_path / "more.jsonl"), "--out", str(tmp_path / "rows.jsonl")])
    held = (tmp_path / "rows-held-out.jsonl").read_text()
    assert held == (tmp_path / "plain-held-out.jsonl").read_text()  # the same lines held out with or without more
    text = (tmp_path / "rows.jsonl").read_text()
    assert all(line in text for line in more) and not any(line in held for line in more)


def test_inputs_cut_from_a_held_out_line_are_held_out_with_it(tmp_path):
    lines = [f"What is the best way to cook dish number {i} tonight" for i in range(40)]
    jsonl.write(tmp_path / "student-lines.jsonl", ({"line": line} for line in lines))
    jsonl.write(tmp_path / "student-guard.jsonl", [{"text": lines[0], "hold": False, "kind": "ordinary"}])
    inputs.main(["--train", str(tmp_path), "--out", str(tmp_path)])
    written = jsonl.read(tmp_path / "inputs.jsonl")
    assert len(read_items(tmp_path / "inputs.jsonl")) == len(written) == 81  # a completion and a fix a line, one guard
    args = ["--student", "A", "--inputs", str(tmp_path / "inputs.jsonl"), "--lines", str(tmp_path / "lines.jsonl")]
    args += ["--hold-out", "39", "--out", str(tmp_path / "rows.jsonl")]
    rows_main(args)
    held = {row["line"] for row in jsonl.read(tmp_path / "rows-held-out.jsonl")}
    assert len(jsonl.read(tmp_path / "rows.jsonl")) == 1 + sum(row["line"] not in held for row in written)
    jsonl.write(tmp_path / "inputs.jsonl", ({k: v for k, v in row.items() if k != "line"} for row in written))
    with pytest.raises(ValueError, match="which line each input was cut from"):
        rows_main(args)


def test_the_student_is_scored_only_by_rules_that_are_named(capsys):
    with pytest.raises(SystemExit):
        predict.main(["--model", "m", "--words", "w", "--items", "i", "--out", "o"])
    assert "required: --mode" in capsys.readouterr().err


def test_extra_text_is_taken_up_to_its_character_budget():
    assert (
        take_chars(["ab", "cde", "f"], 4) == ["ab", "cde"] and take_chars(["ab"], 0) == [] and take_chars([], 9) == []
    )


def test_the_word_counter_reads_through_invisible_characters_and_skips_words_glued_to_others():
    text = "Wi\u00adth 5th br\u00e0th 10px don't ok\u200bthen th caf\u00e9"  # soft hyphen, zero-width space
    assert count([text]) == Counter({"with": 1, "don't": 1, "ok": 1, "then": 1, "th": 1})


def test_training_a_student_prepares_its_own_rows_and_trains_them_with_its_overrides(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(training, "run_command", lambda *args, cwd=None: calls.append((args, cwd)))
    run = StudentRun(
        "LM",
        "LM-x",
        tmp_path / "lines.jsonl",
        size="S4",
        more_lines=tmp_path / "more.jsonl",
        windows=True,
        hold_out=2000,
        overrides=("--seed=3",),
    )
    halo, arch, checkpoint = tmp_path / "halo", tmp_path / "arch", tmp_path / "ckpt"
    train_student(run, arch, tmp_path, checkpoint, halo)
    (_, arch_cwd), (rows, _), (prep, prep_cwd), (sft, sft_cwd) = calls
    assert rows[rows.index("--hold-out") + 1] == "2000" and "--windows" in rows and "--inputs" not in rows
    assert rows[rows.index("--more-lines") + 1] == str(tmp_path / "more.jsonl")
    assert prep[prep.index("--input") + 1] == rows[rows.index("--out") + 1] == str(tmp_path / "rows-LM-x.jsonl")
    config = (tmp_path / "student-LM-x.yaml").read_text()
    assert f"dataset: {tmp_path / 'prep-LM-x'}   #" in config and "prep-A" not in config
    assert sft[-3:] == (f"--output_dir={checkpoint}", f"--model_name_or_path={arch}", "--seed=3")
    assert prep_cwd == sft_cwd == halo
