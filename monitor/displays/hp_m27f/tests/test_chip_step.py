"""The model on the chip: its place in RAM and flash, and its step on the emulator against the rule. (tiles/tests holds the same C to
the rule in every climate, built for the computer.)"""

import numpy as np
import pytest
from tiles import ecosystem as eco
from tiles.chip import blob, plan, program, reference, state

from hp_m27f import display, far, firmware, patch, ram, stub

EVERY = [*eco.BIOMES.values(), eco.HILLS]


def test_the_plan_fits_and_keeps_off_the_words_the_stub_writes():
    plan.check(display.DISPLAY.regions)
    spans = [(a.at, a.end) for a in display.PLAN.values()]
    for word in (ram.KEYS, ram.FONTS, ram.STATICS, ram.CONTROL):
        assert all(end <= word.at or word.end <= at for at, end in spans)


def test_the_blob_fits_its_flash():
    at, raw = display.placed(blob.blob(blob.untrained()))
    assert at == display.BLOB_AT and at + len(raw) <= display.BLOB_END
    with pytest.raises(ValueError, match="its flash has"):
        display.placed(bytes(display.BLOB_END - display.BLOB_AT + 1))


def state_hash(words: np.ndarray) -> int:
    """eco_net.c's hash: FNV-1a over the state's words."""
    h = 2166136261
    for w in words.tolist():
        h = ((h ^ w) * 16777619) & 0xFFFFFFFF
    return h


def test_the_chip_steps_the_rule(dump):
    """On the emulator: START the first biome, two steps under SEED; the state's words and their hash are the rule's."""
    from aeon import gcc
    from test_stub import exec_seed, far_answer, run_stub

    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    p = blob.model()
    image = patch.patched(
        dump, data=[(stub.FAR_AT, far.build().image), (display.BLOB_AT, blob.blob(p))]
    )
    m = None
    for count, (name, arg) in enumerate([("START", 0), ("BUTTON", 3), ("STEPS", 2)], 0x10):
        seed = exec_seed(far.REQUESTS["ECO"], program.OPS[name] | arg << 8)
        m, end, _ = run_stub(image, count, seed, state=m, cycles=True, budget=100_000_000)
        assert end == firmware.TARGET
    want = reference.played(p, EVERY[:1], "33")[-1, 0]
    word = lambda at: int.from_bytes(bytes(m.ram.get(at + i, 0) for i in range(4)), "little")
    got = [word(display.PLAN["glob"].at + 4 * k) for k in range(state.STATE_WORDS)]
    assert got == want.tolist()
    assert far_answer(m).sum == state_hash(want)
    report = {n: word(display.PLAN["report"].at + 4 * k) for k, n in enumerate(plan.REPORT)}
    assert report["STEPS"] == 2
    print({n: v for n, v in report.items() if v})  # instructions, by stage: pytest -s
