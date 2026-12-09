"""The keyboard's jobs as a person meets them, on a computer: the firmware's own C, a scripted model, and a text
field that behaves like one (typing replaces a selection, Backspace deletes it, Right collapses it).
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

from makes_sense.student.tables import header

FIRMWARE = Path(__file__).parents[1] / "firmware"
PASS, SWALLOW = 0, 1
TEXT, SELECT_BACK, RIGHT, BACKSPACE = range(4)


class Out(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("count", ctypes.c_uint8), ("text", ctypes.c_char * 17)]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("keyboard") / "libkeyboard.so"
    sources = [FIRMWARE / "keyboard" / "keyboard.c", FIRMWARE / "keyboard" / "fake_model.c"]
    includes = ["-I", str(FIRMWARE / "engine"), "-I", str(FIRMWARE / "keyboard")]
    flags = ["-std=c11", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", *includes]
    subprocess.run([compiler, *flags, "-o", str(out), *map(str, sources)], check=True)
    library = ctypes.CDLL(str(out))
    library.kb_output.argtypes = [ctypes.POINTER(Out)]
    library.kb_key_char.argtypes = [ctypes.c_char, ctypes.c_uint32]
    for name in ("kb_key_backspace", "kb_key_tab", "kb_key_enter", "kb_key_other", "kb_work"):
        getattr(library, name).argtypes = [ctypes.c_uint32]
    library.kb_open.restype = library.kb_showing.restype = library.kb_holding.restype = ctypes.c_bool
    return library


class Desk:
    """A person typing into a text field, with the keyboard between them."""

    def __init__(self, lib) -> None:
        self.lib, self.now = lib, 0
        self.text, self.selection = "", 0  # the selection is the last `selection` characters
        assert lib.kb_open(None)

    def _apply(self) -> None:
        out = Out()
        while self.lib.kb_output(ctypes.byref(out)):
            if out.kind == TEXT:
                self._insert(out.text.decode())
            elif out.kind == SELECT_BACK:
                self.selection = out.count
            elif out.kind == RIGHT:
                self.selection = 0
            elif out.kind == BACKSPACE:
                self._delete()

    def _insert(self, s: str) -> None:
        self.text = self.text[: len(self.text) - self.selection] + s
        self.selection = 0

    def _delete(self) -> None:
        self.text = self.text[: len(self.text) - (self.selection or 1)]
        self.selection = 0

    def type(self, s: str) -> None:
        for c in s:
            self.now += 120
            if self.lib.kb_key_char(c.encode(), self.now) == PASS:
                self._insert(c)
            self.settle(0)

    def settle(self, ms: int = 1000) -> None:
        """Wait `ms` with the keyboard working, as between keys or in a pause."""
        for _ in range(200):
            self.lib.kb_work(self.now)
            self._apply()
        self.now += ms
        for _ in range(200):
            self.lib.kb_work(self.now)
            self._apply()

    def key(self, name: str) -> int:
        self.now += 120
        verdict = getattr(self.lib, f"kb_key_{name}")(self.now)
        self._apply()
        if verdict == PASS:
            if name == "backspace":
                self._delete()
            elif name == "enter":
                self.text, self.selection = self.text + "\n", 0
            elif name == "tab":
                self._insert("\t")
        return verdict


def test_symbol_table_is_fresh():
    assert (FIRMWARE / "keyboard" / "symbols.h").read_text() == header(), "run python -m makes_sense.student.tables"


def test_a_pause_shows_the_suggestion_selected_and_tab_accepts_it(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    assert desk.text == "say hello" and desk.selection == 2 and lib.kb_showing()
    assert desk.key("tab") == SWALLOW
    assert desk.text == "say hello" and desk.selection == 0 and not lib.kb_showing()


def test_typing_over_a_suggestion_replaces_it(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    desk.type("p")
    assert desk.text == "say help" and not lib.kb_showing()


def test_backspace_removes_only_the_suggestion(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    desk.key("backspace")
    assert desk.text == "say hel"


def test_no_suggestion_when_the_model_says_nothing_or_a_sentence_starts(lib):
    desk = Desk(lib)
    desk.type("say goo")
    desk.settle()
    assert desk.text == "say goo"
    desk.key("enter")
    desk.type("Done. ")
    desk.settle()
    assert desk.text.endswith("Done. ")


def test_a_cursor_key_makes_the_text_unknown_until_enter(lib):
    desk = Desk(lib)
    desk.type("say ")
    desk.key("other")
    desk.type("hel")
    desk.settle()
    assert desk.text == "say hel" and not lib.kb_showing()
    desk.key("enter")
    desk.type("hel")
    desk.settle()
    assert desk.text.endswith("hello")


def test_enter_holds_a_message_once_and_a_second_enter_sends_it(lib):
    desk = Desk(lib)
    desk.type("my pin is 4821")
    assert desk.key("enter") == SWALLOW and lib.kb_holding() and "\n" not in desk.text
    assert desk.key("enter") == PASS and desk.text.endswith("4821\n")
    desk.type("see you soon")
    assert desk.key("enter") == PASS


def test_enter_removes_a_shown_suggestion_first(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    desk.key("enter")
    assert desk.text == "say hel\n"


def test_long_lines_keep_working_past_the_window(lib):
    desk = Desk(lib)
    desk.type("word " * 30 + "hel")
    desk.settle()
    assert desk.text.endswith("hello")


def test_backspace_on_a_suggestion_keeps_the_line_the_keyboard_knows(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    desk.key("backspace")  # removes the suggestion
    desk.settle()  # nothing was deleted from the line, so the same suggestion comes back
    assert desk.text == "say hello" and lib.kb_showing()


def test_a_cursor_key_removes_a_shown_suggestion(lib):
    desk = Desk(lib)
    desk.type("say hel")
    desk.settle()
    desk.key("other")
    assert desk.text == "say hel"
