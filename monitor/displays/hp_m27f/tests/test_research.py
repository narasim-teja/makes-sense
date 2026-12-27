"""The stub's research commands (hp_m27f.research: GRID, EVENTS, PROFILE, COMPACT) on the emulator. The worlds use none of them;
they are part of the stub that has run on the monitor, so what they do is held here."""

import dataclasses
import itertools
import random

import capture
import pytest
from aeon import spr
from mt9700 import riu, scaler
from on_stub import (
    COMMAND_BUS,
    PERIOD,
    SELECT_BUS,
    SR_NOW,
    START,
    last_answer,
    mail,
    mailbox_bytes,
    run_stub,
    words,
)

from hp_m27f import firmware, mailbox, ram, research

# ---- scaler registers the GRID model uses ---------------------------------------------

CTL_BUS = riu.bus_address(scaler.SCALER_SELECT + 0xB8)


# ---- GRID -------------------------------------------------------------------------
#
# A model of the video timing, in cycles: lines of 1000, frames of 6 lines (4 active,
# then 2 of vertical blanking). The once-a-line register dips for the first 100 cycles
# of each active line; ready (+B8 bit 3) is set from the end of the active area for a
# line. Bin 0 counts once at x = 300 of every active line, bin 1 at x = 700 of lines 2
# and 3; both start from 0 each frame and hold afterwards. The tick count advances 10 a
# read.

REF_REG = 0x0B902FB6  # BK0B +B6
REF_BUS = riu.bus_address(scaler.SCALER_SELECT + 0xB6)
LINE, ACTIVE, FRAME = 1000, 4, 6


def in_frame(t):
    return t % (LINE * FRAME)


def ref_value(t):
    f = in_frame(t)
    return 0x77D if f < LINE * ACTIVE and f % LINE < 100 else 0x78B


def ready_value(t):
    return 0x0E if LINE * ACTIVE <= in_frame(t) < LINE * (ACTIVE + 1) else 0x06


def bin_value(x, first_line):
    def value(t):
        f = in_frame(t)
        return sum(1 for line in range(first_line, ACTIVE) if f >= line * LINE + x)

    return value


def model(bins=None):
    bins = {0: bin_value(300, 0), 1: bin_value(700, 2)} if bins is None else bins
    live = {REF_BUS: ref_value, CTL_BUS: ready_value}
    for b in range(32):
        live[riu.bus_address(scaler.SCALER_SELECT + 0xC0 + 2 * b)] = bins.get(b, lambda t: 0)
    return live


# Two passes may run; the anchor falls at the end of frame 0's active area (t ~ 4000).
# The dips are watched from 4000 after it (frame 1's lines 0-3 start at 6000-9000) to
# 6500 after it; the counted frame (frame 2) starts 3 lines after the last dip. Cells
# are 256 cycles wide (shift 8 + 8) and 2 lines tall: 4 x 2.
PARAMS = capture.GridParams(
    k=2,
    ref=REF_REG,
    thr=0x788,
    ref_end=6500,
    t256=LINE << 8,
    o256=3 * LINE << 8,
    limit=20000,
    shift=16,
    cols=4,
    row_lines=2,
    rows=2,
    o_per_bin=0,
    min_total=1,
    mask=0,
    passes=2,
    watch=4000,
)


def run_grid(
    patched,
    params=PARAMS,
    arg=research.GRID_CLEAR,
    live=None,
    count=0x10,
    extra=None,
    command=research.GRID,
    state=None,
):
    seed = {**mail(command, arg), SELECT_BUS: 3, **(extra or {})}
    return run_stub(
        patched,
        count,
        seed,
        ticks=itertools.count(0, 10),
        ram_seed=params.pack(),
        ram_at=research.GRID_PARAMS,
        live=model() if live is None else live,
        budget=2_000_000,
        state=state,
    )


def cells(m, n):
    def h(a):
        return m.ram.get(a, 0) | m.ram.get(a + 1, 0) << 8

    return [(h(research.GRID_AT + 4 * i), h(research.GRID_AT + 4 * i + 2)) for i in range(n)]


def test_grid_takes_the_bins_on_screen_and_bins_each_count_into_its_cell(patched):
    m, end, _ = run_grid(patched)
    a = last_answer(mailbox_bytes(m))
    assert (end, a.done) == (firmware.TARGET, True)
    # one pass took bins 0 and 1; the second found nothing left
    assert (a.cycles, a.sum & 0xFFFF, a.reply) == (
        0b11,
        1,
        research.GRID_READY | research.GRID_DONE,
    )
    # rows of 2 lines; bin 0 at x = 300 (column 1) on every line, bin 1 at x = 700
    # (column 2) on lines 2 and 3: sum = count x bin
    assert cells(m, 8) == [(0, 0), (0, 2), (0, 0), (0, 0), (0, 0), (0, 2), (2, 2), (0, 0)]
    totals = [m.ram.get(research.GRID_TOTALS + 2 * b, 0) for b in range(3)]
    assert totals == [4, 2, 0]  # frame 2's histogram, read at the second anchor


def jittered_ref(late, missing=()):
    """The line reference with each active line's dip seen `late[line]` cycles late (the
    poll's delay) and no dip at all on the lines in `missing`."""

    def value(t):
        f = in_frame(t)
        line, x = divmod(f, LINE)
        if f >= LINE * ACTIVE or line in missing:
            return 0x78B
        return 0x77D if late[line] <= x < late[line] + 100 else 0x78B

    return value


@pytest.mark.parametrize(
    "late, missing",
    [((0, 0, 0, 90), ()), ((30, 0, 50, 60), ()), ((0, 0, 0, 0), (2,))],
    ids=["last-dip-late", "spread", "a-dip-missed"],
)
def test_grid_origin_is_fitted_to_every_dip_not_the_last(patched, late, missing):
    # Watching from 2000 after the anchor sees all four of frame 1's dips. With the last
    # dip as origin, x = 300 fell 60-90 cycles early, into column 0 (cells are 256 wide).
    # The fit's error is the mean lateness (22-35 here), so every count stays where it
    # was; a missed dip counts as the next line's.
    params = dataclasses.replace(PARAMS, watch=2000)
    live = {**model(), REF_BUS: jittered_ref(late, missing)}
    m, end, _ = run_grid(patched, params=params, live=live)
    assert end == firmware.TARGET
    assert cells(m, 8) == [(0, 0), (0, 2), (0, 0), (0, 0), (0, 0), (0, 2), (2, 2), (0, 0)]


@pytest.mark.xfail(
    strict=True,
    reason="known: GRID times a round once, so a later slot's counts land early; timing each slot at"
    " the middle of its read was worse on real content on the chip",
)
def test_grid_times_each_count_when_its_bin_is_read(patched):
    # On the chip's clock, a round reads its K bins one after another (~47 cycles each
    # here). Timed once per round, the second bin's rises are placed a slot early. Here
    # bins 0 and 1 rise together 28 times a line, away from the line's ends, read in one
    # pass; columns are 16 cycles. A rise's time is known only to within a round, so one
    # rise's difference between the bins is S or S - P (S the slot, P the round): mean 0,
    # SD sqrt(S (P - S)) ~ 85 cycles, ~8 cycles over 112. Bin 1's mean column must match
    # bin 0's within 1.5 columns; a slot's bias is 2.9.
    rises = range(150, 850, 25)

    def both(t):
        f = in_frame(t)
        line, x = divmod(f, LINE)
        return sum(1 for li in range(ACTIVE) for r in rises if (li, r) <= (line, x))

    live = model({0: both, 1: both})
    params = dataclasses.replace(PARAMS, shift=12, cols=64, row_lines=ACTIVE, rows=1)
    seed = {**mail(research.GRID, research.GRID_CLEAR), SELECT_BUS: 3}
    m, end, _ = run_stub(
        patched,
        0x10,
        seed,
        ram_seed=params.pack(),
        ram_at=research.GRID_PARAMS,
        live=live,
        budget=4_000_000,
        cycles=True,
    )
    assert end == firmware.TARGET
    c = cells(m, 64)
    one = [s for s, _ in c]  # sum = bin 1's count (bin 0 adds nothing)
    zero = [n - s for s, n in c]
    assert sum(one) == sum(zero) == ACTIVE * len(rises)

    def mean_column(w):
        return sum(i * k for i, k in enumerate(w)) / sum(w)

    assert abs(mean_column(one) - mean_column(zero)) < 1.5


def test_grid_reads_the_scaler_only_with_interrupts_off_and_puts_everything_back(patched):
    m, _, log = run_grid(patched)
    bank = range(SELECT_BUS, SELECT_BUS + 0x200)
    on = True
    for e in log:
        if e[0] == "sr":
            on = bool(e[1] & spr.SR_INTERRUPTS)
        elif (
            e[0] in ("load", "store")
            and e[1] in bank
            and not (e[0] == "load" and e[1] == SELECT_BUS)
        ):
            assert not on, f"{e} with interrupts on"
    assert (m.riu[SELECT_BUS], m.sr_writes[-1]) == (3, SR_NOW)
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


def test_grid_mean_writes_a_byte_per_cell(patched):
    m, _, _ = run_grid(patched, arg=research.GRID_CLEAR | research.GRID_MEAN)
    out = [m.ram.get(research.GRID_OUT + i, 0) for i in range(8)]
    assert out == [255, 0, 255, 255, 255, 0, 8, 255]  # mean bin x 8: (0 + 2 x 1) x 8 / 4


def test_grid_mask_limits_the_bins_and_k_one_takes_one_per_pass(patched):
    params = capture.GridParams(**{**PARAMS.__dict__, "k": 1, "mask": 0b10})
    m, _, _ = run_grid(patched, params)
    a = last_answer(mailbox_bytes(m))
    assert (a.cycles, a.sum & 0xFFFF) == (0b10, 1)
    assert cells(m, 8)[6] == (2, 2) and cells(m, 8)[1] == (0, 0)


def test_grid_chains_passes_one_per_two_frames(patched):
    params = capture.GridParams(**{**PARAMS.__dict__, "k": 1, "passes": 2})
    m, _, _ = run_grid(patched, params)
    a = last_answer(mailbox_bytes(m))
    assert (a.cycles, a.sum & 0xFFFF, a.reply) == (
        0b11,
        2,
        research.GRID_READY | research.GRID_PASSES,
    )
    assert cells(m, 8) == [(0, 0), (0, 2), (0, 0), (0, 0), (0, 0), (0, 2), (2, 2), (0, 0)]


def test_grid_with_no_dip_reports_it(patched):
    live = {**model(), REF_BUS: lambda t: 0x78B}
    m, _, _ = run_grid(patched, live=live)
    a = last_answer(mailbox_bytes(m))
    assert a.reply == research.GRID_READY | research.GRID_NO_REF
    assert cells(m, 8) == [(0, 0)] * 8
    assert (m.riu[SELECT_BUS], m.sr_writes[-1]) == (3, SR_NOW)


def test_grid_counts_each_run_in_grid_seq(patched):
    m, _, _ = run_grid(patched)
    assert (
        int.from_bytes(bytes(m.ram.get(research.GRID_SEQ + i, 0) for i in range(4)), "little") == 1
    )


@pytest.mark.parametrize(
    "change",
    [{"k": 0}, {"k": research.GRID_K_MAX + 1}, {"rows": 64, "cols": 65}, {"ref": REF_REG | 1}],
)
def test_grid_refuses_what_it_cannot_do_and_only_clears(patched, change):
    params = capture.GridParams(**{**PARAMS.__dict__, **change})
    m, end, log = run_grid(patched, params)
    assert (end, m.riu[COMMAND_BUS], m.riu[SELECT_BUS]) == (firmware.TARGET, 0, 3)
    scratch = range(ram.SCRATCH, ram.SCRATCH + 0x100)  # GRID's own state words only
    assert [e for e in log if e[0] == "sr" or (e[0] == "ram" and e[1] not in scratch)] == []
    assert m.regs[9] == 0x1009


# ---- EVENTS -----------------------------------------------------------------------
#
# The same video model. In the window (4 lines from the origin, the counted frame's line 0)
# bin 0 rises at x = 300 of lines 0-3 and bin 1 at x = 700 of lines 2-3. The tick count
# advances 10 a read and a round reads it once, so each rise is logged at most a round late.

TRUE_RISES = [(300, 0), (1300, 0), (2300, 0), (2700, 1), (3300, 0), (3700, 1)]


def event_log(m):
    end = int.from_bytes(bytes(m.ram.get(research.EVENTS_END + i, 0) for i in range(4)), "little")
    data = bytes(m.ram.get(a, 0) for a in range(research.EVENTS_AT, end))
    return capture.event_log(data)


def run_events(patched, params=PARAMS, arg=research.GRID_CLEAR, state=None):
    return run_grid(patched, params, arg, command=research.EVENTS, state=state)


def close(log, rises, late=30, origin_late=20):
    """Every logged (time, bin, 1) is a true rise seen up to `late` cycles after it, timed
    from an origin that is itself up to `origin_late` late (the dips are seen a poll late, and
    the fit is their mean: one tick read of 10 here)."""
    return len(log) == len(rises) and all(
        b == tb and inc == 1 and -origin_late <= t - tt < late
        for (t, b, inc), (tt, tb) in zip(log, rises, strict=True)
    )


def test_events_logs_each_rise_in_the_window_from_the_fitted_origin(patched):
    m, end, _ = run_events(patched)
    a = last_answer(mailbox_bytes(m))
    assert (end, a.done, a.cycles) == (firmware.TARGET, True, 0b11)
    assert close(sorted(event_log(m)), TRUE_RISES)


def test_events_window_starts_where_the_origin_is_moved(patched):
    # two lines later and two lines long: only lines 2 and 3, timed from line 2
    params = dataclasses.replace(PARAMS, o256=5 * LINE << 8, rows=1)
    m, _, _ = run_events(patched, params)
    assert close(sorted(event_log(m)), [(300, 0), (700, 1), (1300, 0), (1700, 1)])


def test_events_appends_pass_after_pass_and_clear_starts_again(patched):
    params = dataclasses.replace(PARAMS, k=1)
    m, _, _ = run_events(patched, params)
    first = event_log(m)  # bin 0's pass, then bin 1's
    assert [b for _, b, _ in first] == [0, 0, 0, 0, 1, 1]
    again, _, _ = run_events(patched, params, arg=0, state=m)
    assert event_log(again) == first + first
    cleared, _, _ = run_events(patched, params, state=again)
    assert event_log(cleared) == first


def test_events_reads_the_scaler_only_with_interrupts_off_and_puts_everything_back(patched):
    m, _, log = run_events(patched)
    bank = range(SELECT_BUS, SELECT_BUS + 0x200)
    on = True
    for e in log:
        if e[0] == "sr":
            on = bool(e[1] & spr.SR_INTERRUPTS)
        elif (
            e[0] in ("load", "store")
            and e[1] in bank
            and not (e[0] == "load" and e[1] == SELECT_BUS)
        ):
            assert not on, f"{e} with interrupts on"
    assert (m.riu[SELECT_BUS], m.sr_writes[-1]) == (3, SR_NOW)
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


def test_events_waits_for_its_window_with_interrupts_on(patched):
    _, _, log = run_events(patched)
    ints = [bool(e[1] & spr.SR_INTERRUPTS) for e in log if e[0] == "sr"]
    # off for the dips, on while waiting, off again for the window, on at the end
    assert [k for k, _ in itertools.groupby(ints)][-4:] == [False, True, False, True]


def test_events_logs_a_rise_of_more_than_15_as_several_words(patched):
    # bin 0 jumps by 40 at x = 300 of line 2 (a stall between two reads, as the chip's
    # first-run cache misses make): the 4-bit increment field holds 15, so 15 + 15 + 10,
    # and the bin field stays clean
    params = dataclasses.replace(PARAMS, k=1, mask=0b1)
    live = model({0: lambda t: 40 if in_frame(t) >= 2300 else 0})
    m, _, _ = run_grid(patched, params, live=live, command=research.EVENTS)
    log = event_log(m)
    assert [(b, inc) for _, b, inc in log] == [(0, 15), (0, 15), (0, 10)]
    assert len({t for t, _, _ in log}) == 1 and close([log[0][:2] + (1,)], [(2300, 0)])


def test_events_stop_when_the_log_is_full(patched):
    # the log pointer two words from the end, no clear: two rises logged, nothing past it
    end_at = research.EVENTS_AT + research.EVENTS_BYTES
    pointer = (end_at - 8).to_bytes(4, "little")
    seed_ram = PARAMS.pack().ljust(research.EVENTS_END - research.GRID_PARAMS, b"\0") + pointer
    m, end, log = run_stub(
        patched,
        0x10,
        {**mail(research.EVENTS, 0), SELECT_BUS: 3},
        ticks=itertools.count(0, 10),
        ram_seed=seed_ram,
        ram_at=research.GRID_PARAMS,
        live=model(),
        budget=2_000_000,
    )
    assert (end, m.riu[COMMAND_BUS]) == (firmware.TARGET, 0)
    logged = [
        e[1] for e in log if e[0] == "ram" and research.EVENTS_AT <= e[1] < research.GRID_REF_LOG
    ]
    assert logged == [end_at - 8, end_at - 4]
    assert (
        int.from_bytes(bytes(m.ram[research.EVENTS_END + i] for i in range(4)), "little") == end_at
    )


# A schedule: entry 0 writes BK03 +B5 = 1 at 500 and then every line (4 times), entry 1
# writes it back to 0 at 800 and every line. Each write lands in sub-bank 3 at its time
# (up to a round late: rounds here take ~6 tick reads of 10), is logged with increment 0,
# and the select byte goes back to the bins.
SCHEDULE = [
    capture.EventWrite(500 << 8, LINE << 8, 4, 3, 0xB5, 1),
    capture.EventWrite(800 << 8, LINE << 8, 4, 3, 0xB5, 0),
]
B5_BUS = (3 << 32) | riu.bus_address(scaler.SCALER_SELECT + 0xB5)


def run_scheduled(patched, schedule=SCHEDULE, params=PARAMS):
    data = capture.GridParams(**{**params.__dict__, "writes": len(schedule)}).pack()
    data += b"".join(w.pack() for w in schedule)
    return run_stub(
        patched,
        0x10,
        {**mail(research.EVENTS, research.GRID_CLEAR), SELECT_BUS: 3},
        ticks=itertools.count(0, 10),
        ram_seed=data,
        ram_at=research.GRID_PARAMS,
        live=model(),
        budget=2_000_000,
    )


def test_events_makes_each_scheduled_write_at_its_time_and_logs_it(patched):
    m, end, log = run_scheduled(patched)
    assert (end, m.riu[COMMAND_BUS]) == (firmware.TARGET, 0)
    marks = [(t, b) for t, b, inc in event_log(m) if inc == 0]
    want = sorted((t + LINE * i, e) for e, t in ((0, 500), (1, 800)) for i in range(4))
    # two passes (bins 0-1, then nothing left to take): the first runs the schedule
    assert [b for _, b in marks] == [b for _, b in want]
    assert all(-20 <= t - tt < 80 for (t, _), (tt, _) in zip(marks, want, strict=True))
    b5 = [
        e[3]
        for e in log
        if e[0] == "store" and e[1] == riu.bus_address(scaler.SCALER_SELECT + 0xB5)
    ]
    assert b5 == [1, 0] * 4
    assert m.riu[B5_BUS] == 0  # written in sub-bank 3, the last write 0
    rises = sorted(e for e in event_log(m) if e[2])
    assert close(rises, TRUE_RISES, late=80)  # the bins are still read in sub-bank 8


def test_events_puts_the_select_back_after_each_write_with_interrupts_off(patched):
    m, _, log = run_scheduled(patched)
    on, selected = True, None
    for e in log:
        if e[0] == "sr":
            on = bool(e[1] & spr.SR_INTERRUPTS)
        elif e[0] == "store" and e[1] == SELECT_BUS:
            selected = e[3]
        elif e[0] == "store" and e[1] == riu.bus_address(scaler.SCALER_SELECT + 0xB5):
            assert (on, selected) == (False, 3)
        elif e[0] == "load" and e[1] in range(SELECT_BUS + 0x180, SELECT_BUS + 0x200):
            assert selected == scaler.HIST_BINS[0]  # a bin read: the bins are selected
    assert (m.riu[SELECT_BUS], m.sr_writes[-1]) == (3, SR_NOW)
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


def test_a_schedule_costs_an_idle_round_nothing(patched):
    # On the chip a separate check for the next write made every round ~12 cycles longer
    # (~68 -> ~80), which moved where the spikes are logged. With time as on the chip, a round
    # that sees no rise (the commonest) costs 108 cycles here (two bin reads of RIU_READ and the
    # loop), with a write scheduled or not.
    def idle_round(schedule):
        data = capture.GridParams(**{**PARAMS.__dict__, "writes": len(schedule)}).pack()
        data += b"".join(w.pack() for w in schedule)
        _, _, log = run_stub(
            patched,
            0x10,
            {**mail(research.EVENTS, research.GRID_CLEAR), SELECT_BUS: 3},
            ram_seed=data,
            ram_at=research.GRID_PARAMS,
            live=model(),
            budget=5_000_000,
            cycles=True,
        )
        ticks = [e[1] for e in log if e[0] == "tick"]
        rounds = [b - a for a, b in itertools.pairwise(ticks) if b - a > 100]
        return max(set(rounds), key=rounds.count)

    late = capture.EventWrite(100 * LINE << 8, 0, 1, 3, 0xB5, 0)
    assert idle_round([]) == idle_round([late]) == 108


def test_events_runs_the_schedule_again_each_pass(patched):
    params = dataclasses.replace(PARAMS, k=1)  # two passes: bin 0, then bin 1
    m, _, _ = run_scheduled(patched, SCHEDULE[:1], params)
    assert [b for _, b, inc in event_log(m) if inc == 0] == [0] * 8


def test_events_refuses_more_writes_than_it_holds(patched):
    params = capture.GridParams(**{**PARAMS.__dict__, "writes": research.EV_WRITES_MAX + 1})
    m, end, log = run_grid(patched, params, command=research.EVENTS)
    assert (end, m.riu[COMMAND_BUS]) == (firmware.TARGET, 0)
    assert [e for e in log if e[0] == "sr"] == []


def run_auto(patched, auto, count):
    return run_stub(
        patched,
        count - 1,
        {SELECT_BUS: 3},
        ticks=itertools.count(0, 10),
        ram_seed=PARAMS.pack()
        + bytes(0xF8 - len(PARAMS.pack()))
        + bytes(4)
        + auto.to_bytes(4, "little"),
        ram_at=research.GRID_PARAMS,
        live=model(),
        budget=2_000_000,
    )


def test_auto_runs_grid_on_its_own_and_leaves_the_mailbox_alone(patched):
    m, end, log = run_auto(patched, research.AUTO_MAGIC | 4, 0x30)  # 0x30 & 0xF == 0
    assert end == firmware.TARGET
    assert (
        int.from_bytes(bytes(m.ram.get(research.GRID_SEQ + i, 0) for i in range(4)), "little") == 1
    )
    assert m.ram.get(ram.SCRATCH + research.GRID_COMMAND) == research.GRID
    assert cells(m, 8)[6] == (2, 2)  # bin 1's two counts in their cell (its mean was 8)
    mailbox_bus = range(riu.bus_address(mailbox.MAILBOX), riu.bus_address(mailbox.MAILBOX) + 0x20)
    assert [e for e in log if e[0] == "store" and e[1] in mailbox_bus] == []


def test_auto_writes_nothing_in_the_regions_the_program_keeps(patched):
    m, _, _ = run_auto(patched, research.AUTO_MAGIC | 4, 0x30)
    kept = (ram.WORLD, ram.SHARED, ram.Area(ram.STATICS.at, ram.STATICS.size))
    assert not [a for a in m.ram for u in kept if u.at <= a < u.end]


def test_auto_with_the_events_bit_runs_events(patched):
    m, end, _ = run_auto(patched, research.AUTO_MAGIC | research.AUTO_EVENTS | 4, 0x30)
    assert end == firmware.TARGET
    assert m.ram.get(ram.SCRATCH + research.GRID_COMMAND) == research.EVENTS
    assert (
        int.from_bytes(bytes(m.ram.get(research.GRID_SEQ + i, 0) for i in range(4)), "little") == 1
    )
    assert close(sorted(event_log(m)), TRUE_RISES)


@pytest.mark.parametrize(
    "auto,count", [(research.AUTO_MAGIC | 4, 0x31), (0x12345604, 0x30), (0, 0x30)]
)
def test_auto_waits_its_turn_and_needs_the_magic(patched, auto, count):
    m, _, log = run_auto(patched, auto, count)
    assert [e for e in log if e[0] == "sr"] == []
    assert research.GRID_SEQ not in m.ram or m.ram[research.GRID_SEQ] == 0


# ---- PROFILE: the firmware's own time between passes -------------------------------------


def set_ms(m, ms: int) -> None:
    """Put the firmware's millisecond count at `ms` in a machine's RAM, for its next run."""
    m.ram.update({firmware.MS_COUNTER + i: (ms >> 8 * i) & 0xFF for i in range(4)})


def profile_header(m) -> capture.Profile:
    data = bytes(
        m.ram.get(research.PROFILE_AT + i, 0)
        for i in range(research.PROFILE_END - research.PROFILE_AT)
    )
    return capture.Profile.parse(data)


def profile_seed(passes, spin=0, threshold=0):
    return words(capture.profile(passes, spin, threshold))


def test_profile_starts_with_its_arguments_and_keeps_the_command(patched):
    seed = profile_seed(3, spin=320, threshold=1600)
    m, end, _ = run_stub(
        patched,
        0x10,
        seed,
        ticks=(500,),
        ram_seed=(7).to_bytes(4, "little"),
        ram_at=firmware.MS_COUNTER,
    )
    h = profile_header(m)
    assert end == firmware.TARGET
    assert (h.remaining, h.spin, h.threshold, h.passes, h.entries) == (3, 320, 1600, 0, 0)
    assert (h.ms_start, h.ms_end) == (7, 7)
    assert m.riu[COMMAND_BUS] == research.PROFILE and m.riu[COMMAND_BUS + 1] == 0


def test_profile_times_the_firmware_between_passes_and_logs_the_long_stretches(patched):
    seed = profile_seed(3, spin=0, threshold=1600)
    m, _, _ = run_stub(patched, 0x10, seed, ticks=(1000,))
    exit_time = 1000
    want, logged = [], []
    for ms, ttcr in [(0, 2000), (0, 50_000), (2, 1000)]:  # the last after a timer restart
        set_ms(m, ms)
        t = ms * PERIOD + ttcr
        fw = t - exit_time
        want.append(fw)
        if fw > 1600:
            logged.append((ms, fw))
        # this pass: its time, then the spin's first read and one turn, 40 cycles on
        m, _, _ = run_stub(patched, 0x10, {}, ticks=(ttcr, ttcr + 10, ttcr + 50), state=m)
        exit_time = t + 40
    h = profile_header(m)
    a = last_answer(mailbox_bytes(m))
    assert (h.remaining, h.passes, h.longest) == (0, 3, max(want))
    assert h.firmware == sum(fw // 16 * 16 for fw in want)
    assert h.long == tuple(logged)
    assert (h.turns, h.spun, h.ms_end) == (3, 3 * 32, 2)  # 40 spun a pass, 32 in 16ths
    assert (a.done, a.cycles, a.sum) == (True, 3, max(want))


def test_profile_spins_its_share_across_a_timer_restart(patched):
    m, _, _ = run_stub(patched, 0x10, profile_seed(2, spin=1008), ticks=(0,))
    set_ms(m, 0)
    ticks = (344_000, 344_100, 344_900, 100, 700)  # turns: +800, +200 (restart), +600
    m, _, log = run_stub(patched, 0x10, {}, ticks=ticks, state=m)
    h = profile_header(m)
    assert (h.turns, h.spun) == (3, 1600)
    assert [e for e in log if e[0] == "tick"][-1] == ("tick", 700)  # stopped once 1008 had passed
    assert m.riu[COMMAND_BUS] == research.PROFILE  # one pass of two: still running


def test_profile_reads_the_millisecond_count_again_if_it_moved(patched):
    m, _, _ = run_stub(patched, 0x10, profile_seed(2), ticks=(0,))
    m, _, _ = run_stub(
        patched,
        0x10,
        {},
        ticks=(300_000, 5, 10, 20),
        state=m,
        live={firmware.MS_COUNTER: iter([4, 5, 5, 5])},
    )
    h = profile_header(m)
    assert h.longest == 5 * PERIOD + 5  # the time taken with the count that held, 5
    assert h.ms_end == 5


def test_profile_log_stops_at_its_end(patched):
    m, _, _ = run_stub(patched, 0x10, profile_seed(2, threshold=16), ticks=(0,))
    full = research.PROFILE_END
    m.ram.update({research.PROFILE_AT + 28 + i: (full >> 8 * i) & 0xFF for i in range(4)})
    m, _, log = run_stub(patched, 0x10, {}, ticks=(5000, 5000, 5001), state=m)
    assert not [e for e in log if e[0] == "ram" and e[1] >= research.PROFILE_END]
    assert profile_header(m).longest == 5000


def test_profile_of_no_passes_is_only_cleared(patched):
    seed = {
        **profile_seed(1),
        **{riu.bus_address(r): 0 for r in (mailbox.CYCLES[0], mailbox.CYCLES[0] + 1)},
    }
    m, _, log = run_stub(patched, 0x10, seed, ticks=(0,))
    assert m.riu[COMMAND_BUS] == 0 and [e for e in log if e[0] == "ram"] == []


def test_profile_keeps_every_register_the_caller_keeps(patched):
    m, _, _ = run_stub(patched, 0x10, profile_seed(2, spin=16), ticks=(0,))
    m, _, _ = run_stub(patched, 0x10, {}, ticks=(100, 110, 200), state=m)
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]


def test_profile_refuses_spins_it_cannot_ask_for():
    with pytest.raises(ValueError):
        capture.profile(10, spin=17)
    with pytest.raises(ValueError):
        capture.profile(0)


# ---- COMPACT: EVENTS' log a byte an event ------------------------------------------------


def event_words(events) -> bytes:
    return b"".join(
        (t << research.EVENT_TIME_SHIFT | b << research.EVENT_BIN_SHIFT | n).to_bytes(4, "little")
        for t, b, n in events
    )


def compact_run(patched, events, k=31):
    words = event_words(events)
    end = (research.EVENTS_AT + len(words)).to_bytes(4, "little")
    first, _, _ = run_stub(patched, 0x10, {}, ram_seed=end, ram_at=research.EVENTS_END)
    m, done, log = run_stub(
        patched,
        0x10,
        words_seed_compact(k),
        ram_seed=words,
        ram_at=research.EVENTS_AT,
        state=first,
        budget=2_000_000,
    )
    a = last_answer(mailbox_bytes(m))
    data = bytes(m.ram.get(research.COMPACT_AT + i, 0) for i in range(a.cycles))
    return m, done, a, data, log


def words_seed_compact(k):
    return words(capture.compact(k))


def test_compact_keeps_the_log_and_takes_a_byte_for_a_plain_count(patched):
    events = [(100, 31, 1), (176, 31, 1), (316, 31, 1), (392, 31, 1)]
    _, done, a, data, _ = compact_run(patched, events)
    assert done == firmware.TARGET and a.done and a.sum == 4
    assert data == bytes([100, 76, 140, 76])
    assert capture.compact_log(data, 31) == events


def test_compact_escapes_what_a_byte_cannot_say(patched):
    events = [
        (50, 31, 1), (50, 31, 15), (50, 31, 2),  # a stall's words, at one time
        (126, 3, 1),  # another bin
        (200, 1, 0),  # a scheduled write
        (900, 31, 1),  # 700 cycles on
        (40, 31, 1), (116, 31, 1),  # the next pass starts again
    ]  # fmt: skip
    _, _, a, data, _ = compact_run(patched, events)
    assert a.sum == len(events)
    assert capture.compact_log(data, 31) == events
    assert data.count(research.COMPACT_ESCAPE) >= 6


def test_compact_stops_before_its_end(patched):
    events = [(t * 1000, 31, 1) for t in range(1, 1000)]  # every one an escape: 5 bytes each
    _, _, a, data, log = compact_run(patched, events)
    cap = (research.COMPACT_END - research.COMPACT_AT) // 5
    assert a.cycles == 5 * a.sum and cap - 1 <= a.sum <= cap
    assert not [e for e in log if e[0] == "ram" and e[1] >= research.COMPACT_END]
    assert capture.compact_log(data, 31) == events[: a.sum]


def test_compact_agrees_with_the_log_on_random_logs(patched):
    rng = random.Random(7)
    t, events = 0, []
    for _ in range(400):
        t += rng.choice([64, 76, 140, 204, 300, 0])
        events.append((t, rng.choice([31, 31, 31, 31, 0, 14]), rng.choice([1, 1, 1, 1, 2, 0, 15])))
    _, _, a, data, _ = compact_run(patched, events)
    assert a.sum == len(events) and capture.compact_log(data, 31) == events


def test_compact_keeps_every_register_the_caller_keeps(patched):
    m, _, _, _, _ = compact_run(patched, [(10, 31, 1), (99, 2, 3)])
    kept = [0, 1, *range(3, 23)]
    assert [m.regs[r] for r in kept] == [START[r] for r in kept]
