"""The mailbox stub, run in the emulator on the patched image: it counts every pass, serves
the mailbox and calls the far image, keeping every register its caller keeps."""

import capture
import pytest
from aeon import gcc, spr
from mt9700 import riu, scaler
from on_stub import (
    CLOCK_HZ,
    COMMAND_BUS,
    COUNTER_BUS,
    FREE_FLASH,
    FREE_RAM,
    MARK,
    SELECT_BUS,
    SR_NOW,
    STACK_POINTER,
    START,
    TTMR_NOW,
    last_answer,
    mail,
    mailbox_bytes,
    run_stub,
    scaler_byte,
    words,
)
from tiles.chip import plan

from hp_m27f import display, far, firmware, mailbox, patch, ram, research, serdb, stub


@pytest.fixture(scope="module")
def far_image():
    if not gcc.available():
        pytest.skip("no container runtime for gcc")
    return far.build()


@pytest.fixture(scope="module")
def patched_far(dump, far_image) -> bytes:
    return patch.patched(dump, data=[(stub.FAR_AT, far_image.image)])


def test_on_other_passes_it_only_counts(patched):
    _, end, log = run_stub(patched, 0x1234, {})
    assert end == firmware.TARGET
    assert log == [
        ("load", COUNTER_BUS, 2),
        ("store", COUNTER_BUS, 2, 0x1235),
        ("load", COMMAND_BUS, 1),  # the mailbox: no command
    ]


def test_the_count_wraps_at_16_bits(patched):
    _, _, log = run_stub(patched, 0xFFFF, {})
    assert log[1] == ("store", COUNTER_BUS, 2, 0x0000)


@pytest.mark.parametrize("count", [0x10, 0x1FFF])
def test_it_keeps_every_register_the_caller_keeps(patched, count):
    m, _, _ = run_stub(patched, count, {})
    kept = [0, 1, *range(3, 23)]  # the stack pointer, TARGET's arguments and link, callee-saved
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


# ---- the mailbox ------------------------------------------------------------------


def test_a_request_refuses_an_argument_the_mailbox_byte_cannot_hold():
    with pytest.raises(ValueError):
        mailbox.request(mailbox.ECHO, mailbox.ARGUMENT_MAX + 1)  # bit 7 is not kept


def test_echo_answers_the_argument_plus_one_and_the_pass_count(patched):
    m, end, _ = run_stub(patched, 0x0BB7, mail(mailbox.ECHO, 41))
    a = last_answer(mailbox_bytes(m))
    assert end == firmware.TARGET
    assert (a.done, a.reply, a.cycles & 0xFFFF) == (True, 42, 0x0BB8)


@pytest.mark.parametrize("index", range(len(mailbox.INFO_ITEMS)))
def test_info_reports_the_special_register_or_the_clock(patched, index):
    item = mailbox.INFO_ITEMS[index]
    m, end, _ = run_stub(patched, 0x10, mail(mailbox.INFO, index), ticks=(7,))
    a = last_answer(mailbox_bytes(m))
    want = {
        mailbox.CLOCK: CLOCK_HZ,
        spr.TICK_COUNT: 7,
        spr.SR: SR_NOW,
        spr.TIMER_MODE: TTMR_NOW,
    }.get(item, 0x5A000000 | item)
    assert (end, a.done, a.cycles) == (firmware.TARGET, True, want)


def test_info_past_its_items_reports_nothing(patched):
    _, _, log = run_stub(patched, 0x10, mail(mailbox.INFO, len(mailbox.INFO_ITEMS)))
    assert [e for e in log if e[0] == "store"][1:] == [("store", COMMAND_BUS, 1, 0)]


@pytest.mark.parametrize("seed", [mail(22, 0), mail(28, 0), mail(0x7E, 9)])
def test_an_unknown_command_is_only_cleared(patched, seed):
    m, end, log = run_stub(patched, 0x10, seed)
    assert end == firmware.TARGET
    assert m.riu[COMMAND_BUS] == 0
    assert [e for e in log if e[0] == "store"][1:] == [("store", COMMAND_BUS, 1, 0)]


@pytest.mark.parametrize(
    "seed",
    [
        mail(mailbox.ECHO, 1),
        mail(mailbox.INFO, 8),
    ],
)
def test_serving_the_mailbox_keeps_every_register_the_caller_keeps(patched, seed):
    m, _, _ = run_stub(patched, 0x10, seed, ticks=(5, 9, 20, 27))
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


@pytest.mark.parametrize(
    "steps",
    [mailbox.request(mailbox.ECHO, 7), mailbox.peek(0x20000), mailbox.poke(FREE_RAM, 5)],
)
def test_a_request_writes_the_command_last_then_waits_for_it_to_clear(steps):
    command = [
        i for i, s in enumerate(steps) if isinstance(s, serdb.Write) and s.reg == mailbox.MAILBOX
    ]
    assert command == [len(steps) - 3]
    assert steps[-2:] == [serdb.Wait(mailbox.MAILBOX), serdb.Read(mailbox.MAILBOX, mailbox.SPAN)]


# ---- PEEK and POKE ----------------------------------------------------------------


def test_peek_reads_flash_past_the_image(patched):
    seed = words(mailbox.peek(FREE_FLASH + 8))
    m, end, _ = run_stub(patched, 0x10, seed)
    a = last_answer(mailbox_bytes(m))
    want = int.from_bytes(MARK[8:12], "little")
    assert (end, a.done, a.cycles, a.sum) == (firmware.TARGET, True, FREE_FLASH + 8, want)


def test_poke_writes_free_ram_and_reads_it_back(patched):
    seed = words(mailbox.poke(FREE_RAM + 4, 0xDEADBEEF))
    m, _, log = run_stub(patched, 0x10, seed)
    a = last_answer(mailbox_bytes(m))
    assert (a.done, a.cycles, a.sum) == (True, FREE_RAM + 4, 0xDEADBEEF)
    assert ("ram", FREE_RAM + 4, 4, 0xDEADBEEF) in log


@pytest.mark.parametrize(
    "addr", [ram.SCRATCH, mailbox.POKE_RANGE[1], 0xB0003002, 0xA0203A20, 0x9000]
)
def test_poke_refuses_outside_free_ram_or_unaligned(patched, addr):
    m, _, log = run_stub(patched, 0x10, words(mailbox.poke(addr, 1)))
    assert m.riu[COMMAND_BUS] == 0
    assert [e for e in log if e[0] == "ram"] == []
    assert [e for e in log if e[0] == "store"][1:] == [("store", COMMAND_BUS, 1, 0)]


def test_data_goes_only_into_erased_sectors_past_the_image(dump):
    with pytest.raises(ValueError):
        patch.patched(dump, data=[(0x20000, b"x")])  # inside the firmware


# ---- seeing: the scaler's statistics ----------------------------------------------


def test_scwrite_keeps_every_register_the_caller_keeps(patched):
    m, _, _ = run_stub(patched, 0x10, {**mail(mailbox.SCWRITE, 8), SELECT_BUS: 3})
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


@pytest.mark.parametrize("offset", [0xB5, 0xB6])
def test_scwrite_writes_one_scaler_byte_and_returns_the_old_one(patched, offset):
    seed = {
        **words(mailbox.poke(0, 0)),  # zero the address and value fields first
        **mail(mailbox.SCWRITE, 3),
        SELECT_BUS: 7,
        scaler_byte(3, offset): 0x89,
        riu.bus_address(mailbox.CYCLES[0]): offset,
        riu.bus_address(mailbox.SUM): 0x41,
    }
    seed.pop(COMMAND_BUS, None)
    seed[COMMAND_BUS] = mailbox.SCWRITE
    m, end, log = run_stub(patched, 0x10, seed)
    a = last_answer(mailbox_bytes(m))
    assert (end, a.done, a.sum & 0xFF) == (firmware.TARGET, True, 0x89)
    assert m.riu[scaler_byte(3, offset)] == 0x41
    assert (m.riu[SELECT_BUS], m.sr_writes) == (7, [SR_NOW & ~spr.SR_INTERRUPTS, SR_NOW])
    bank = range(SELECT_BUS + 1, SELECT_BUS + 0x200)  # the scaler bank but its select byte
    assert [e[1] for e in log if e[0] == "store" and e[1] in bank] == [
        riu.bus_address(scaler.SCALER_SELECT + offset)
    ]


# ---- PEEK2 --------------------------------------------------------------


def test_peek2_reads_two_words_then_continues(patched):
    blob = bytes(range(32))
    first, _, _ = run_stub(
        patched,
        0x10,
        {**words(capture.peek2(FREE_RAM)), COMMAND_BUS: mailbox.PEEK2},
        ram_seed=blob,
        ram_at=FREE_RAM,
    )
    m, _, _ = run_stub(
        patched, 0x10, {**words(capture.peek2()), COMMAND_BUS: mailbox.PEEK2}, state=first
    )
    out = capture.read_bytes(mailbox_bytes(first) + "\n" + mailbox_bytes(m))
    assert out == blob[:16]


def test_read_out_rounds_up_to_whole_requests():
    steps = capture.read_out(0xB0003000, 20)
    commands = [s for s in steps if isinstance(s, serdb.Write) and s.reg == mailbox.MAILBOX]
    assert len(commands) == 3


# ---- the far image: EXEC and the far tick ---------------------------------------------------


def far_answer(m):
    return last_answer(mailbox_bytes(m))


def exec_seed(request: int, cycles: int = 0) -> dict[int, int]:
    return {**mail(mailbox.EXEC, request), **words(mailbox.word(*mailbox.CYCLES, cycles))}


def test_exec_about_answers_the_images_length_and_crc(patched_far, far_image):
    m, end, _ = run_stub(patched_far, 0x10, exec_seed(far.REQUESTS["ABOUT"]), budget=100_000)
    a = far_answer(m)
    assert end == firmware.TARGET and a.done
    head = far_image.image[: stub.FAR_HEADER]
    assert a.cycles == int.from_bytes(head[8:12], "little") == len(far_image.image) - 16
    assert a.sum == int.from_bytes(head[12:16], "little")


def test_exec_selftest_answers_the_batterys_hash(patched_far):
    hashes = set()
    for seed in (1, 2):
        m, _, _ = run_stub(
            patched_far,
            0x10,
            exec_seed(far.REQUESTS["SELFTEST"], seed),
            cycles=True,
            budget=2_000_000,
        )
        hashes.add(far_answer(m).cycles)
    assert len(hashes) == 2  # the seed reaches the battery


def test_exec_without_a_far_image_only_clears(patched):
    m, end, log = run_stub(patched, 0x10, exec_seed(far.REQUESTS["ABOUT"]))
    assert end == firmware.TARGET and m.riu[COMMAND_BUS] == 0
    assert not [e for e in log if e[0] == "ram"]


@pytest.mark.parametrize("request_", [far.REQUESTS["ABOUT"], far.REQUESTS["SELFTEST"]])
def test_a_far_request_keeps_every_register_the_caller_keeps(patched_far, request_):
    m, _, _ = run_stub(patched_far, 0x10, exec_seed(request_, 5), cycles=True, budget=2_000_000)
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


def test_a_far_request_writes_ram_only_in_the_far_images_own(patched_far):
    _, _, log = run_stub(
        patched_far, 0x10, exec_seed(far.REQUESTS["SELFTEST"], 3), cycles=True, budget=2_000_000
    )
    stores = {e[1] for e in log if e[0] == "ram"}
    scratch = {ram.SCRATCH + stub.FAR_LINK + i for i in range(0, 12, 4)}
    frames = range(STACK_POINTER - 1024, STACK_POINTER)  # its calls, on the caller's stack
    # the first request of a new image: what an older one started is turned off, and its world and its hold on the buttons forgotten
    head = display.PLAN["head"].at
    forgotten = {head + 4 * plan.WORLD_HEAD.index(n) for n in ("MAGIC", "RUNNING")}
    cleared = {mailbox.FAR_TICK, research.GRID_AUTO, stub.KEYS_AT, *forgotten}

    def allowed(a: int) -> bool:
        return (
            a in range(ram.STATICS.at, ram.STATICS.end)
            or a in scratch
            or a in frames
            or a in cleared
        )

    assert stores and all(allowed(a) for a in stores)


def tick_word(n: int) -> bytes:
    return (mailbox.TICK_MAGIC | n).to_bytes(4, "little")


@pytest.mark.parametrize("count,due", [(0x40, True), (0x41, False), (0x7F, False)])
def test_the_far_tick_runs_every_two_to_the_n_passes(patched_far, count, due):
    # the stub counts the pass first, so a count of 0x3F becomes 0x40
    _, _, log = run_stub(
        patched_far, count - 1, {}, ram_seed=tick_word(6), ram_at=mailbox.FAR_TICK, budget=200_000
    )
    called = any(e[0] == "ram" and e[1] in range(ram.STATICS.at, ram.STATICS.end) for e in log)
    assert called == due


@pytest.mark.parametrize("word", [b"\0\0\0\0", (0x12340006).to_bytes(4, "little")])
def test_the_far_tick_needs_its_magic(patched_far, word):
    _, _, log = run_stub(patched_far, 0x3F, {}, ram_seed=word, ram_at=mailbox.FAR_TICK)
    assert not any(e[0] == "ram" for e in log)


def test_the_far_tick_leaves_the_mailbox_to_be_served(patched_far):
    m, end, _ = run_stub(
        patched_far,
        0x3F,
        mail(mailbox.ECHO, 41),
        ram_seed=tick_word(6),
        ram_at=mailbox.FAR_TICK,
        budget=200_000,
    )
    assert end == firmware.TARGET and last_answer(mailbox_bytes(m)).reply == 42


def test_the_far_tick_keeps_every_register_the_caller_keeps(patched_far):
    m, _, _ = run_stub(
        patched_far, 0x3F, {}, ram_seed=tick_word(6), ram_at=mailbox.FAR_TICK, budget=200_000
    )
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]
