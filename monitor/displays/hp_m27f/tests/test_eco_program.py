"""The program round the worlds (tiles/c/program.c) on the emulator: how often steps start, frames of whole steps, the buttons and the held
SEED, new worlds, the room for a picture; with a light model and a picture that only notes what it is asked (tests/chip_program.py),
then a step of the real model through the far tick."""

import itertools

import numpy as np
import pytest
from chip_program import Chip, Untagged, started, with_light_model
from tiles import ecosystem as eco
from tiles import garden as world
from tiles.chip import blob, buttons, plan, reference, state
from tiles.chip import program as numbers

from hp_m27f import buttons as keys
from hp_m27f import display, far, ram, stub

LANDS = len(eco.BIOMES)
STEP = numbers.step_every(numbers.YEAR_MINUTES)  # ms
SEED_BUTTON = 1 << buttons.NEW_KEY


@pytest.fixture(scope="module")
def images():
    from aeon import gcc

    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    return {
        "seen": with_light_model("seen_picture.c"),
        "blind": with_light_model("no_picture.c"),
        "eco": far.build(),
    }


# ---------------------------------------------------------------- the year


def test_a_year_is_forty_minutes_of_the_steps_the_model_learned():
    assert numbers.YEAR_MINUTES == 40 and STEP == 250
    assert abs(STEP * numbers.YEAR_STEPS / 60_000 - numbers.YEAR_MINUTES) < 0.1
    assert numbers.STEP_MS == STEP


def test_steps_start_as_often_as_the_year_asks(images):
    c = started(images["blind"])
    c.run_for(1000)
    t, done = c.head("T"), c.run_for(6000)
    gaps = np.diff(done)
    assert abs(len(done) - 6000 / STEP) <= 1 and abs(gaps.mean() - STEP) < 3
    assert abs(gaps - STEP).max() < 60  # a tick and a pass
    assert c.head("T") - t == len(done)  # the model's clock: one a step, whatever the ms say
    assert c.ask("YEAR", 80) == (2 * STEP, 80)
    c.run_for(600)
    assert abs(len(c.run_for(6000)) - 6000 / (2 * STEP)) <= 1
    assert c.ask("YEAR", numbers.YEAR_MOST + 1) == (2 * STEP, 80)  # too long: as it was
    assert c.ask("YEAR", numbers.YEAR_MOST) == (
        numbers.step_every(numbers.YEAR_MOST),
        numbers.YEAR_MOST,
    )
    assert c.ask("YEAR") == (STEP, numbers.YEAR_MINUTES)


def test_a_world_held_up_does_not_run_fast_afterwards(images):
    c = started(images["blind"])
    c.run_for(1000)
    c.tick(after=5000)
    assert len(c.run_for(2000)) <= 2000 / STEP + 1


def test_steps_asked_for_are_not_paced(images):
    c = started(images["blind"])
    began = c.ms
    c.ask("STEPS", 5)
    assert c.head("STEPS") == 5 and c.ms - began < 2 * STEP
    assert c.head("RUNNING") == 0


# ---------------------------------------------------------------- the picture


def test_without_a_picture_show_is_refused(images):
    c = started(images["blind"])
    assert c.ask("SHOW", 1)[0] == c.ask("CELLS", 1)[0] == 0xFFFFFFFF


def test_a_frame_is_of_one_whole_step_and_the_picture_hears_of_every_step(images):
    c = started(images["seen"], 2)
    c.ask("SHOW", 1)
    phases, begun = [], 0
    for _ in range(260):
        c.tick()
        if c.seen("begun") != begun and c.head("STEPS") >= 2:
            phases.append(c.seen("phase"))
            assert c.seen("moved") == c.head("STEPS")  # the creatures' moves, told once a step
        begun = c.seen("begun")
    assert c.head("STEPS") > 10 and c.seen("done") > 40
    assert c.seen("torn") == 0
    assert min(phases) < 60 and max(phases) > 200  # of 256: frames all the way between steps
    assert (c.seen("land"), c.seen("seed")) == (2, state.SEED)
    assert c.seen("sprouts") > 0
    assert c.report("FRAMES") == c.seen("done")


def test_a_world_stopped_in_the_middle_of_a_step_is_still_drawn(images):
    c = started(images["seen"])
    c.ask("SHOW", 1)
    c.run_for(600)
    c.ask("RUN", 0)
    c.put("STAGE", plan.STAGES.index("act"))
    done = c.seen("done")
    c.run_for(500)
    assert c.seen("done") > done
    c.ask("RUN", 1)
    steps = c.head("STEPS")
    c.run_for(300)
    assert c.head("STEPS") > steps


def test_the_world_goes_on_when_the_display_is_taken_in_the_middle_of_a_frame(images):
    c = started(images["seen"])
    c.ask("SHOW", 1)
    c.tick()
    assert c.seen("begun") == c.seen("done") + 1  # the first frame takes more than a tick
    c.ask("SHOW", 0)
    steps, begun = c.head("STEPS"), c.seen("begun")
    c.run_for(1_000)
    assert c.head("STEPS") >= steps + 3 and c.seen("begun") == begun
    c.ask("SHOW", 1)
    c.run_for(300)
    assert c.seen("done") > 0 and c.seen("torn") == 0


def test_the_picture_draws_again_when_the_firmware_has_written_fonts(images):
    c = started(images["seen"])
    c.ask("SHOW", 1)
    c.run_for(300)
    again = c.seen("again")
    c.m.write(stub.FONTS_AT, (7).to_bytes(4, "little"), width=4)
    c.run_for(100)
    assert c.seen("again") == again + 1 and c.report("REDRAWS") == 1


def test_the_statics_fit_with_the_worlds_picture(images):
    size = images["eco"].program["__bss_end"] - images["eco"].program["__bss_start"]
    room = ram.STATICS.size
    print({"statics": size, "of": room, "without a picture": images["blind"].program["__bss_end"] - images["blind"].program["__bss_start"]})  # fmt: skip
    assert room == 7936 and size <= room


# ---------------------------------------------------------------- the buttons


def script():
    """(ms, buttons down) a tick each 50 ms: into world mode by the chord, kept down long after; SEED pressed, held, held
    with another, held across the end of world mode."""
    out, ms = [], 1_000

    def hold(down, for_ms):
        nonlocal ms
        for _ in range(for_ms // 50):
            out.append((ms, down))
            ms += 50

    chord = sum(1 << k for k in buttons.CHORD)
    hold(0, 200)
    hold(SEED_BUTTON, 2_500)  # out of world mode: the firmware's
    hold(0, 200)
    hold(chord, 2_100)
    hold(chord, 2_500)  # world mode began with SEED down: no new world
    hold(SEED_BUTTON, 2_500)  # nor when the other is let go
    hold(0, 200)
    hold(SEED_BUTTON, 150)  # a press
    hold(0, 200)
    hold(SEED_BUTTON, 5_000)  # held: one new world, no press
    hold(0, 200)
    hold(SEED_BUTTON, 2_050)  # and another
    hold(0, 200)
    hold(SEED_BUTTON, 1_950)  # not quite: a press
    hold(0, 200)
    hold(SEED_BUTTON, 1_000)  # another button during it: neither
    hold(SEED_BUTTON | 0b1000, 500)
    hold(SEED_BUTTON, 2_500)
    hold(0, 200)
    hold(0b1000, 2_500)  # another button held
    hold(0, 200)
    hold(1 << buttons.MENU_KEY, 2_300)  # out of world mode
    hold(0, 200)
    hold(SEED_BUTTON, 2_500)
    return out


def presses():
    """(ms, buttons down) a tick each 50 ms: a chord button alone, a chord tapped, the chord held into world mode,
    a tap of each button, the menu button held out of it, then a press the firmware should see at once."""
    script, ms = [], 1_000

    def hold(down, for_ms):
        nonlocal ms
        for _ in range(for_ms // 50):
            script.append((ms, down))
            ms += 50

    hold(0, 200)
    hold(0b0010, 500)  # button 2 alone: held back CHORD_MS, then the firmware's
    hold(0, 200)
    hold(0b0010, 100)  # the chord tapped: never the firmware's, no world mode
    hold(0b0110, 300)
    hold(0, 200)
    hold(0b0100, 50)  # the chord held: button 3 first, button 2 a tick later
    hold(0b0110, 2_200)
    hold(0, 300)
    for k in range(4):  # each button tapped: its action
        hold(1 << k, 150)
        hold(0, 300)
    hold(0b0010, 2_500)  # held too long: no action
    hold(0, 300)
    hold(1 << buttons.MENU_KEY, 2_300)  # the menu button held: world mode ends while it is down
    hold(0, 300)
    hold(0b1000, 200)  # out of world mode, not a chord button: the firmware's at once
    hold(0, 200)
    return script


def ruled(script):
    """What the rule says of a script, a tick each: (ms, buttons down, hidden from the firmware, the action, a new world)."""
    rule = buttons.Buttons()
    out = []
    for ms, down in script:
        hidden, action = rule.tick(ms, down)
        out.append((ms, down, hidden, action, rule.new))
    return out


def test_the_rule_of_a_held_seed():
    said = ruled(script())
    assert sum(new for *_, new in said) == 2
    seed = world.ACTIONS.index("SEED")
    assert [a for *_, a, _ in said if a] == [seed] * 2 + [4]  # CALL, tapped during the hold


def test_the_rule_of_the_chord_and_the_taps():
    said = ruled(presses())
    assert [a for *_, a, _ in said if a] == [1, 2, 3, 4]  # each tap, and nothing for the long hold
    assert not any(new for *_, new in said)
    assert not said[-1][2]  # out of world mode at the end


@pytest.mark.parametrize("those", [script, presses])
def test_the_programs_buttons_follow_the_rule(images, those):
    c = Chip(images["blind"])
    c.ask("START", 3)
    land, seed = 3, state.SEED
    for ms, down, hidden, pressed, new in ruled(those()):
        c.ms = ms
        c.put("ACTION", 0)
        c.tick(down, after=0)
        assert (c.word(stub.KEYS_AT) == stub.KEYS_MAGIC) == hidden, (ms, down)
        if new:  # the next biome in turn, from the seed the light model makes of the ms
            land, seed = (land + 1) % LANDS, ms
        assert (c.head("LAND"), c.head("SEED")) == (land, seed), (ms, down)
        assert c.head("ACTION") == pressed, (ms, down)


def test_a_new_world_runs_on_and_is_drawn(images):
    c = started(images["seen"], 1)
    c.ask("SHOW", 1)
    c.ask("WORLD", 1)
    c.run_for(3_500)  # no source: the burn-in byte is held (Scaler's frame edge bit never moves)
    held = c.head("DISPLAY")
    assert held >> 16 == keys.BURN_IN_HELD
    lands, again = c.seen("lands"), c.seen("again")
    c.run_for(buttons.LONG_MS + 200, down=SEED_BUTTON)
    assert c.head("LAND") == 2 and c.head("SEED") != state.SEED
    assert (c.seen("land"), c.seen("seed")) == (2, c.head("SEED"))
    assert c.seen("lands") == lands + 1 and c.seen("again") == again + 1
    assert c.head("RUNNING") == 1 and c.head("DISPLAY") == held
    c.run_for(1_000)
    assert c.head("LAND") == 2 and c.head("ACTION") == 0
    assert c.head("STEPS") >= 3 and c.seen("torn") == 0
    assert c.ask("NEW", 77) == (0, 0)
    assert (c.head("LAND"), c.head("SEED")) == (3, 77)


def test_no_world_no_new_one(images):
    c = Chip(images["blind"])
    assert c.ask("NEW", 5)[0] == c.ask("RUN", 1)[0] == c.ask("START", LANDS)[0] == 0xFFFFFFFF
    c.ask("WORLD", 1)
    c.run_for(buttons.LONG_MS + 200, down=SEED_BUTTON)
    assert c.head("MAGIC") == 0


# ---------------------------------------------------------------- the real model, and the image


def test_the_far_tick_steps_the_rule(images):
    """RUN alone, a stage or more a tick: after two steps the state is the rule's."""
    p = blob.untrained(1)
    c = Chip(images["eco"], blob.blob(p))
    c.m.tags = Untagged()
    c.ask("START", 1)
    c.ask("RUN", 1)
    for _ in range(200):
        c.tick()
        if c.head("STEPS") == 2:
            break
    want = reference.played(p, list(eco.BIOMES.values())[1:2], "00")[-1, 0]
    got = [c.word(display.PLAN["glob"].at + 4 * k) for k in range(state.STATE_WORDS)]
    assert got == want.tolist()


def test_the_image_and_its_blob_are_apart_in_flash(images):
    spans = [
        (stub.FAR_AT, stub.FAR_AT + len(images["eco"].image)),
        (display.BLOB_AT, display.BLOB_AT + len(blob.blob(blob.untrained()))),
    ]
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans))
    assert spans[-1][1] <= display.BLOB_END
