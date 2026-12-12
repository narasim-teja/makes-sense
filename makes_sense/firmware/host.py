"""The keyboard's C built for this computer and driven through ctypes, for the tests and the parity checks.

`library` compiles the keyboard's jobs with the real engine (`model`) or the scripted stand-in (`fake`) into a
shared library; `Desk` is a person typing into a text field with that keyboard between them.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

from makes_sense.student.packed_words import MAX_WORD

HERE = Path(__file__).parent
JOBS = ("keyboard/keyboard.c", "keyboard/words.c", "keyboard/guard.c", "keyboard/secrets.c")
ENGINES = {"model": "engine/model.c", "fake": "keyboard/fake_model.c"}
PASS, SWALLOW = 0, 1
TEXT, SELECT_BACK, RIGHT, BACKSPACE = range(4)
OFF, GHOST_TEXT, TAB_ONLY = range(3)  # kb_mode_t
KEY_MS = 120  # time between two typed keys
SETTLE_CALLS = 2000  # calls of kb_work that finish any job: a fix reads at most a few hundred symbols


class Out(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("count", ctypes.c_uint8), ("text", ctypes.c_char * (MAX_WORD + 2))]


def library(out_dir: Path, engine: str) -> ctypes.CDLL:
    """The keyboard compiled into `out_dir` with `engine` ("model" or "fake"), its functions typed."""
    compiler = shutil.which("cc")
    if compiler is None:
        raise RuntimeError("no C compiler (cc) on PATH")
    out = out_dir / f"libkeyboard-{engine}.so"
    sources = [HERE / s for s in (*JOBS, ENGINES[engine])]
    includes = ["-I", str(HERE / "engine"), "-I", str(HERE / "keyboard")]
    flags = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", *includes]
    subprocess.run([compiler, *flags, "-o", str(out), *map(str, sources), "-lm"], check=True)
    lib = ctypes.CDLL(str(out))
    lib.kb_open.argtypes = [ctypes.c_char_p] * 3
    lib.kb_output.argtypes = [ctypes.POINTER(Out)]
    lib.kb_key_char.argtypes = [ctypes.c_char, ctypes.c_uint32]
    for name in ("kb_key_backspace", "kb_key_tab", "kb_key_enter", "kb_key_enter_modified", "kb_key_other", "kb_work"):
        getattr(lib, name).argtypes = [ctypes.c_uint32]
    for name in (
        "kb_open",
        "kb_showing",
        "kb_offering",
        "kb_holding",
        "kb_words_open",
        "kb_words_has",
        "kb_guard_open",
    ):
        getattr(lib, name).restype = ctypes.c_bool
    for name in ("kb_has_secret", "kb_guard_holds"):
        getattr(lib, name).argtypes = [ctypes.c_char_p, ctypes.c_uint16]
        getattr(lib, name).restype = ctypes.c_bool
    lib.kb_set_mode.argtypes = [ctypes.c_int]
    lib.kb_mode.restype = ctypes.c_int
    lib.kb_light_top.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)]
    lib.kb_light_top.restype = ctypes.c_uint8
    lib.kb_words_has.argtypes = [ctypes.c_char_p, ctypes.c_uint8]
    lib.kb_guard_score.argtypes = [ctypes.c_char_p, ctypes.c_uint16]
    lib.kb_guard_score.restype = ctypes.c_float
    return lib


class Desk:
    """A person typing into a text field, with the keyboard between them: typing replaces a selection, Backspace
    deletes it (or one character), Right collapses it."""

    def __init__(self, lib: ctypes.CDLL, model: bytes, words: bytes, guard: bytes) -> None:
        self.lib, self.now = lib, 0
        self.text, self.selection = "", 0  # the selection is the last `selection` characters
        self._keep = (model, words, guard)  # the keyboard reads them in place
        if not lib.kb_open(model, words, guard):
            raise ValueError("the keyboard cannot read the packed model, word list or guard")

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
                for _ in range(out.count):
                    self._delete()

    def _insert(self, s: str) -> None:
        self.text = self.text[: len(self.text) - self.selection] + s
        self.selection = 0

    def _delete(self) -> None:
        self.text = self.text[: len(self.text) - (self.selection or 1)]
        self.selection = 0

    def type(self, s: str, settle: bool = True) -> None:
        """Type `s` a key at a time; with `settle`, the keyboard works between keys, else it only sees them."""
        for c in s:
            self.now += KEY_MS
            if self.lib.kb_key_char(c.encode(), self.now) == PASS:
                self._insert(c)
            self._apply()
            if settle:
                self.settle(0)

    def settle(self, ms: int = 1000) -> None:
        """Let the keyboard finish what it is doing, wait `ms`, and let it finish again."""
        for wait in (0, ms):
            self.now += wait
            for _ in range(SETTLE_CALLS):
                self.lib.kb_work(self.now)
                self._apply()

    def key(self, name: str) -> int:
        self.now += KEY_MS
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

    @property
    def selected(self) -> str:
        return self.text[len(self.text) - self.selection :] if self.selection else ""
