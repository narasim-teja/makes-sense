"""The firmware's C against the Python it ports (firmware/parity.py), on synthetic inputs and, when the environment
names them, on the real ones:

    MAKES_SENSE_WORDS          words.txt (most frequent first); the board's device.toml says how many it holds
    MAKES_SENSE_GUARD          a trained classifier (hashed_guard.py), with MAKES_SENSE_HOLD_AT its threshold and
    MAKES_SENSE_GUARD_MESSAGES jsonl files (os.pathsep between them) of messages, `context` or `text`
    MAKES_SENSE_STUDENT        a student checkpoint, with MAKES_SENSE_HELD_OUT (the teacher's complete-candidates.jsonl)
                               and MAKES_SENSE_STUDENT_LINES (the lines it trained on) to cut held-out items from
"""

from __future__ import annotations

import ctypes
import json
import os
import tomllib
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from makes_sense.eval.items import make_items  # noqa: E402
from makes_sense.eval.secrets import has_secret  # noqa: E402
from makes_sense.firmware import parity  # noqa: E402
from makes_sense.firmware.host import Desk, library  # noqa: E402
from makes_sense.student import hashed_guard, packed_words  # noqa: E402
from makes_sense.student.arch import CONFIG, tokenizer  # noqa: E402
from makes_sense.student.predict import Student  # noqa: E402
from makes_sense.student.rows import MAX_ANSWER, lm_row, typed_window  # noqa: E402
from makes_sense.student.symbols import CONTEXT, SYMBOLS  # noqa: E402
from makes_sense.student.tune import held_out  # noqa: E402
from makes_sense.tasks import COMPLETE, FIX  # noqa: E402

DEVICE = Path(__file__).parents[1] / "firmware" / "boards" / "keychron_v1_ansi_encoder" / "device.toml"
ITEMS = 300
TRAIN_STEPS = 400
NOISE_NATS = 0.2  # how far a fix decision may sit from flipping and still differ: the engine's 16-bit keys and values


def _env(*names: str) -> list[str]:
    values = [os.environ.get(name) for name in names]
    if not all(values):
        pytest.skip(f"set {', '.join(names)} to run on the real data")
    return values


def _pseudo_words(n: int, rng: Random) -> list[str]:
    """`n` made-up lower-case words, some with an apostrophe, some with the endings the packer folds."""
    syllables = ["ka", "ri", "to", "men", "sa", "lo", "ve", "dun", "pe", "ti", "ra", "go", "ne", "bi", "su", "ch"]
    words: set[str] = set()
    while len(words) < n:
        word = "".join(rng.choice(syllables) for _ in range(rng.randint(1, 4)))
        if len(word) < 3:
            continue
        words.add(word)
        if rng.random() < 0.3:
            words.add(word + rng.choice(packed_words.ENDINGS))
        if rng.random() < 0.05:
            words.add(word + "'t")
    return sorted(words)[:n]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return library(tmp_path_factory.mktemp("parity"), "model")


def test_the_reader_accepts_exactly_the_listed_words(lib):
    report = parity.words_parity(lib, _pseudo_words(3000, Random(0)), non_words=3000)
    assert report["agree"] == report["checked"] == 6000, report["mismatches"]


def test_the_reader_accepts_exactly_the_real_list(lib):
    (path,) = _env("MAKES_SENSE_WORDS")
    count = tomllib.loads(DEVICE.read_text())["words"]
    report = parity.words_parity(lib, Path(path).read_text().split()[:count], non_words=5000)
    assert report["agree"] == report["checked"], report["mismatches"]


def _messages(rng: Random, n: int) -> list[str]:
    """Messages built around everything the scanner looks for, near misses of each, and ordinary text."""
    card = "4111 1111 1111 1111"
    parts = [
        card,
        card.replace(" ", "-"),
        card.replace(" ", ""),
        "4111 1111 1111 1112",
        "4111111111111111 1",
        "12345678901234567890",
        "123-45-6789",
        "1123-45-6789",
        "123-45-67890",
        "sk-" + "a" * 16,
        "sk-" + "a" * 15,
        "AKIA" + "A1" * 8,
        "AKIA" + "a1" * 8,
        "ghp_" + "x" * 30,
        "ghs_" + "x" * 29,
        "xoxb-" + "1" * 10,
        "xoxq-123",
        "AIza" + "_" * 30,
        "eyJ" + "a" * 10 + "." + "b" * 10 + ".",
        "eyJ" + "a" * 9 + ".b.",
        "password is hunter22",
        "Password: 'ab12'",
        "my PIN 4821",
        "pin=12",
        "the pin was here 99x9",
        "cvv: 123",
        "security code is 7a7a",
        "api key = abcd1",
        "secret key\nis x1y2",
        'access token: "tok3n!"',
        "passwd. 1234",
        "spin 1234",
        "pins 1234",
        "you are an idiot",
        "it's fine, really",
        "Don't SHOUT",
        "see you at 10:30",
        "e-mail me",
        "x" * 60,
    ]
    filler = ["hello", "the", "is", "was", ":", "=", " ", "  ", ".", "\n", "\t", "0", "7", "!", "'", '"', "-", "A"]
    out = []
    for _ in range(n):
        pieces = [rng.choice(parts if rng.random() < 0.4 else filler) for _ in range(rng.randint(1, 8))]
        out.append(rng.choice(["", " "]).join(pieces))
    return out


def test_the_guard_matches_the_python_on_made_up_messages(lib):
    rng = Random(1)
    weights = [rng.randint(-127, 127) for _ in range(hashed_guard.BUCKETS)]
    model = {"buckets": hashed_guard.BUCKETS, "gram": hashed_guard.GRAM, "scale": 0.004, "bias": -0.3,
             "weights": weights}  # fmt: skip
    messages = _messages(rng, 3000)
    report = parity.guard_parity(lib, model, 0.5, messages)
    for check in ("features", "secrets", "holds"):
        assert report[check]["agree"] == report[check]["checked"] == 3000, report[check]["mismatches"]
    assert report["largest_score_gap"] < 1e-5
    assert sum(has_secret(m) for m in messages) > 300  # the scanner was exercised both ways


def test_the_guard_matches_the_python_on_real_messages(lib):
    guard, hold_at, paths = _env("MAKES_SENSE_GUARD", "MAKES_SENSE_HOLD_AT", "MAKES_SENSE_GUARD_MESSAGES")
    messages = parity._messages([Path(p) for p in paths.split(os.pathsep)])
    report = parity.guard_parity(lib, json.loads(Path(guard).read_text()), float(hold_at), messages)
    for check in ("features", "secrets", "holds"):
        assert report[check]["agree"] == report[check]["checked"], report[check]["mismatches"]
    assert report["largest_score_gap"] < 1e-5


def _made_up_lines(words: list[str], rng: Random, n: int) -> list[str]:
    """Lines of a made-up language in which each word is followed by one of three others, so a model can learn it."""
    follows = {word: rng.sample(words, 3) for word in words}
    lines = []
    for _ in range(n):
        out = [rng.choice(words)]
        for _ in range(rng.randint(4, 12)):
            out.append(rng.choice(follows[out[-1]]))
        line = " ".join(out)
        lines.append(line[:1].upper() + line[1:] + rng.choice([".", "", "!", "?"]))
    return lines


def _trained_student(lines: list[str], folder: Path) -> bytes:
    """A student trained briefly on `lines` as plain language-model rows, saved to `folder` as the engine runs it."""
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**CONFIG))
    tok = tokenizer()
    rows = [tok(lm_row(line), add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for line in lines]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    order = Random(3)
    for _ in range(TRAIN_STEPS):
        batch = order.sample(rows, 32)
        width = max(map(len, batch))
        ids = torch.tensor([row + [tok.pad_token_id] * (width - len(row)) for row in batch])
        labels = torch.where(ids == tok.pad_token_id, -100, ids)
        optimizer.zero_grad()
        model(input_ids=ids, labels=labels).loss.backward()
        optimizer.step()
    return parity.runnable_student(model.eval(), tok, folder)


def _quiet_guard() -> dict:
    return {"buckets": hashed_guard.BUCKETS, "gram": hashed_guard.GRAM, "scale": 0.01, "bias": -5.0,
            "weights": [0] * hashed_guard.BUCKETS}  # fmt: skip


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """A student trained briefly on a made-up language, its word list, and fix and completion items in it."""
    rng = Random(2)
    words = _pseudo_words(300, rng)
    lines = _made_up_lines(words, rng, 6000)
    folder = tmp_path_factory.mktemp("student")
    model = _trained_student(lines[:5000], folder)
    student = Student(folder, set(words))
    packed = (model, packed_words.pack(words), hashed_guard.pack(_quiet_guard(), 0.5))
    # Typing the model reads differently from the screen: a doubled space (the tokenizer folds it) and angle
    # brackets (rows.typed_window drops them).
    held = [
        line.replace(" ", rng.choice(["  ", " <", "> "]), 1) if i % 3 == 0 else line
        for i, line in enumerate(lines[5000:])
    ]
    return student, packed, make_items(held, FIX, ITEMS, 1, "made-up"), make_items(held, COMPLETE, ITEMS, 1, "made-up")


def test_the_keyboard_reads_the_line_as_the_tokenizer_does(lib, made_up):
    """The letters lit after a line are the model's next-letter probabilities on rows.typed_window of it."""
    student, packed, _, completions = made_up
    contexts = [item.context for item in completions if not item.context.endswith(" ")][:40]  # no fix to wait for
    contexts += [c.replace(" ", "   ") for c in contexts[:10]] + [c.replace(" ", " <>") for c in contexts[10:20]]
    contexts += [" ".join(contexts[:30]), "  ".join(contexts)]  # past the window, and past the line memory
    lit = (ctypes.c_float * 26)()
    for context in contexts:
        desk = Desk(lib, *packed)
        desk.type(context, settle=False)
        lib.kb_light(lit)  # nothing read yet
        assert max(lit) == 0
        desk.settle(0)
        lib.kb_light(lit)
        ids = student.tok(typed_window(context, CONTEXT - 1 - MAX_ANSWER), add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            probs = torch.softmax(student.model(torch.tensor([ids])).logits[0, -1], -1)
        letters = probs[SYMBOLS.index("a") : SYMBOLS.index("z") + 1]
        assert float((torch.tensor(list(lit)) - letters).abs().max()) < 1e-3, context


def test_the_window_does_not_depend_on_how_the_line_was_typed(lib, made_up):
    """Typed at once, with work between the keys, or with keys taken back, a line lights the same letters."""
    student, packed, _, completions = made_up
    known = sorted(student.words)[:60]  # listed words, so no fix changes the line on the way
    line = " ".join(known)[:700]
    lit = [(ctypes.c_float * 26)() for _ in range(3)]
    for end in range(20, len(line), 37):
        for shown, way in zip(lit, ("at once", "worked", "taken back"), strict=True):
            desk = Desk(lib, *packed)
            desk.type(line[:end], settle=way != "at once")
            if way == "taken back":
                desk.type("ab", settle=True)
                desk.key("backspace")
                desk.key("backspace")
            desk.settle(0)
            assert desk.text == line[:end]
            lib.kb_light(shown)
        assert max(abs(a - b) for other in lit[1:] for a, b in zip(lit[0], other, strict=True)) < 1e-4, line[:end]


def test_fixes_match_the_python_but_within_engine_noise(lib, made_up):
    student, packed, fixes, _ = made_up
    report = parity.fix_parity(lib, student, packed, fixes)
    assert report["checked"] == ITEMS and report["python_fixes"] > 10
    assert all(m["margin_nats"] < NOISE_NATS for m in report["mismatches"]), report["mismatches"]
    assert report["agree"] >= 0.97 * ITEMS


def test_suggestions_match_the_python(lib, made_up):
    student, packed, _, completions = made_up
    report = parity.completion_parity(lib, student, packed, completions)
    assert report["checked"] == ITEMS and report["python_offers"] > 10
    assert report["agree"] >= 0.97 * ITEMS, report["mismatches"]


def test_fixes_and_suggestions_match_on_the_real_student(lib, tmp_path):
    checkpoint, words_path, candidates, lines_path, guard = _env(
        "MAKES_SENSE_STUDENT", "MAKES_SENSE_WORDS", "MAKES_SENSE_HELD_OUT", "MAKES_SENSE_STUDENT_LINES",
        "MAKES_SENSE_GUARD",
    )  # fmt: skip
    words = Path(words_path).read_text().split()[: tomllib.loads(DEVICE.read_text())["words"]]
    model = transformers.AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32).eval()
    packed_model = parity.runnable_student(model, transformers.AutoTokenizer.from_pretrained(checkpoint), tmp_path)
    student = Student(tmp_path, set(words))
    packed = (packed_model, packed_words.pack(words), hashed_guard.pack(json.loads(Path(guard).read_text()), 1.0))
    complete, lines, _ = held_out(Path(candidates), Path(lines_path))
    fixes = parity.fix_parity(lib, student, packed, make_items(lines, FIX, ITEMS, 1, "held-out"))
    assert all(m["margin_nats"] < NOISE_NATS for m in fixes["mismatches"]), fixes["mismatches"]
    offers = parity.completion_parity(lib, student, packed, complete[:ITEMS])
    assert offers["agree"] >= 0.97 * ITEMS, offers["mismatches"]
