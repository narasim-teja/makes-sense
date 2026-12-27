"""The steps that drive the worlds (hp_m27f.drive), carried out on the program as the stub would: what each leaves."""

import pytest
from aeon import gcc
from chip_program import HEAD, Chip, with_light_model
from mt9700 import riu
from tiles.chip import program as numbers

from hp_m27f import display, drive, far, mailbox, stub
from hp_m27f.__main__ import main
from hp_m27f.serdb import Read, Wait, Write


@pytest.fixture(scope="module")
def image():
    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    return with_light_model("seen_picture.c")


def carried_out(c: Chip, steps) -> str:
    """The steps on the program: each write to its register, and the command served before the wait for it. What serdb would
    print. (tests/test_stub.py has the stub serve the same commands.)"""
    reg = lambda r: c.io(riu.bus_address(r), 1, None)
    half = lambda r: reg(r) | reg(r + 1) << 8
    out = []
    for s in steps:
        if isinstance(s, Write):
            assert s.mask == 0xFF
            c.io(riu.bus_address(s.reg), 1, s.value)
        elif isinstance(s, Wait):
            asked, low = half(mailbox.CYCLES[0]) | half(mailbox.CYCLES[1]) << 16, half(mailbox.SUM)
            if reg(mailbox.MAILBOX) == mailbox.POKE:
                assert mailbox.POKE_RANGE[0] <= asked < mailbox.POKE_RANGE[1]
                cycles, total = asked, half(mailbox.REPLY) << 16 | low
                c.m.write(asked, total.to_bytes(4, "little"), width=4)
            else:
                assert reg(mailbox.MAILBOX) == mailbox.EXEC
                c.call("far_main", reg(mailbox.MAILBOX + 1))
                at = c.m.program["far_answer"]
                cycles, total = c.word(at), c.word(at + 4)
            for r, v in zip((*mailbox.CYCLES, mailbox.SUM, mailbox.REPLY), (cycles, cycles >> 16, total, total >> 16), strict=True):  # fmt: skip
                c.io(riu.bus_address(r), 1, v & 0xFF)
                c.io(riu.bus_address(r + 1), 1, v >> 8 & 0xFF)
            c.io(riu.bus_address(mailbox.MAILBOX), 1, 0)
        else:
            assert isinstance(s, Read)
            data = " ".join(f"{reg(s.reg + k):02x}" for k in range(s.n))
            out.append(f"0x{s.reg:06X}: {data}")
    return "\n".join(out)


def asked(c: Chip, steps) -> list[mailbox.Answer]:
    got = mailbox.answers(carried_out(c, steps))
    assert got and all(a.done for a in got)
    return got


def test_start_shows_a_running_world_and_stop_gives_the_monitor_back(image):
    c = Chip(image)
    asked(c, drive.start("island"))
    assert c.head("LAND") == drive.LANDS.index("island") and c.head("RUNNING") == 1
    assert c.word(mailbox.FAR_TICK) == mailbox.TICK_MAGIC  # every pass of the main loop
    c.run_for(1_000)
    assert c.head("STEPS") >= 2 and c.seen("done") > 0
    asked(c, drive.world_mode(True))
    assert c.word(stub.KEYS_AT) == stub.KEYS_MAGIC
    asked(c, drive.stop())
    assert (c.word(mailbox.FAR_TICK), c.word(stub.KEYS_AT), c.head("RUNNING")) == (0, 0, 0)
    shown = c.io(riu.bus_address(0x101DA0), 1, None) & 1  # window 5's first bit
    assert not shown and c.head("DISPLAY") == 0


def test_the_other_steps_do_what_they_say(image):
    c = Chip(image)
    asked(c, drive.start())
    (a,) = asked(c, drive.about())
    assert (a.cycles, a.sum) == tuple(
        int.from_bytes(image.image[k : k + 4], "little") for k in (8, 12)
    )
    asked(c, drive.new(0xABCDEF))
    assert (c.head("LAND"), c.head("SEED")) == (1, 0xABCDEF)
    (a,) = asked(c, drive.year(80))
    assert (a.cycles, a.sum) == (numbers.step_every(80), 80)
    asked(c, drive.run(False))
    assert c.head("RUNNING") == 0
    asked(c, drive.run(True))
    c.run_for(1_500)
    steps, frames = asked(c, drive.read("STEPS", "FRAMES"))
    assert steps.cycles == c.head("STEPS") > 0 and frames.cycles == c.seen("done") > 0
    begun = c.seen("begun")
    asked(c, drive.show(False))
    c.run_for(500)
    assert c.seen("begun") == begun
    (a,) = asked(c, drive.world_mode(True))
    assert a.sum & 1


def test_arguments_out_of_range_are_refused():
    for wrong in (lambda: drive.new(1 << 24), lambda: drive.year(numbers.YEAR_MOST + 1), lambda: drive.start("moon")):  # fmt: skip
        with pytest.raises(ValueError):
            wrong()


def test_the_command_prints_the_steps_and_decodes_the_answers(monkeypatch, capsys):
    import io

    from hp_m27f.serdb import script

    def said(*args, stdin=""):
        monkeypatch.setattr("sys.argv", ["hp_m27f", "worlds", *args])
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        main()
        return capsys.readouterr().out

    assert said("start", "desert") == script(drive.start("desert"))
    assert said("mode", "on") == script(drive.world_mode(True))
    assert said("read", "STEPS", "FRAMES") == script(drive.read("STEPS", "FRAMES"))
    assert said("new", "0x10") == script(drive.new(16))
    done = "0x101D10: 00 10 07 00 00 00 2c 01 00 00 05 00"
    assert said("answer", stdin=done) == "cycles 300  sum 0x70005\n"
    assert said("answer", stdin=done.replace(": 00", ": 1e")) == "not answered\n"
    no = "0x101D10: 00 10 07 00 00 00 ff ff ff ff 00 00"
    assert said("answer", stdin=no).startswith("refused")


@pytest.mark.parametrize("bytes_", ["failed", "00 10 07", ""])
def test_a_read_that_failed_is_not_an_answer(bytes_):
    """serdb prints "failed": its fa is no byte."""
    with pytest.raises(mailbox.ReadFailed):
        mailbox.answers(f"w 101d10 1e\n0x101D10: {bytes_}\n")


def test_a_program_with_no_world_refuses(image):
    c = Chip(image)
    (a, *_) = asked(c, drive.run(True))
    assert drive.said(a).startswith("refused")


def test_the_words_the_steps_reach_are_the_programs():
    assert HEAD["LAND"] == display.PLAN["head"].at + 16
    assert far.REQUESTS["ECO"] <= mailbox.ARGUMENT_MAX
