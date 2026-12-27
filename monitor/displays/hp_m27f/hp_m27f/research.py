"""The stub's research commands: GRID, EVENTS, PROFILE and COMPACT. **The worlds use none of them.**

They were written to learn what the chip can do: GRID and EVENTS time the scaler's luma histogram to see the screen from the
chip, COMPACT packs EVENTS' log, and PROFILE times the firmware. They are still here because the stub that has run on the real
monitor contains them, and the stub is kept byte for byte as it ran (tests/test_patch.py pins it): one without them would be
smaller, and untried. They run only when asked, and write RAM the worlds use, so never while a world runs.

Each command's constants come with what it does; the `*_source` functions are its part of the stub's assembly, which
hp_m27f.stub puts together. tests/capture.py is the computer's side, and tests/test_research.py runs them on the emulator.
"""

from aeon import spr
from aeon.assembler import split
from mt9700 import riu
from mt9700.scaler import HIST_BINS, HIST_CONTROL, SCALER_SELECT

from . import ram
from .firmware import MS_COUNTER
from .mailbox import CYCLES, MAILBOX, REPLY, SUM
from .ram import SCRATCH

SR, SR_INTERRUPTS = spr.SR, spr.SR_INTERRUPTS
TICK_COUNT, TIMER_MODE = spr.TICK_COUNT, spr.TIMER_MODE


def _low(reg: int) -> int:
    """The offset of a register's bus address from its high half."""
    return split(riu.bus_address(reg))[1]


# ---- GRID and EVENTS

# GRID makes a picture of the screen from the luma histogram, on the chip. The bins count
# live (one count per 64 pixels of a bin) for one frame after an arm (an edge on BK07 +B8
# bit 2), then hold; +B8 bit 3 is "ready"; an arm clears them (measured). So
# one pass: wait for ready (the anchor: the end of a frame's active area), read all 32
# totals (that frame's histogram), re-arm, choose the next K bins not yet taken whose
# total is at least GP_MIN_TOTAL (and in GP_MASK, unless it is 0), watch GP_REF (BK0B +B6,
# which dips below GP_THR once per active line and not in vertical blanking) from
# GP_WATCH to GP_REF_END cycles after the anchor, logging each dip, then from the origin +
# GP_O256 + (K - 1) x GP_O_PER_BIN (1/256 cycles; the count lags its pixels by about half
# a round). The origin is the start of the last dip's line as fitted to all the pass's
# dips: the mean of each dip's offset from a grid of lines GP_T256 apart (a dip more than
# half a line late is a missed one, so it counts as the next line). One dip is seen up to
# one poll late (~110 cycles, uniform; ~50 dips a pass), so the fit holds the origin to a
# few cycles where the last dip alone wandered by ~55 (measured). It reads the K bins each
# round and adds each rise d of bin b to its cell: sum += d x b, count += d. Rows come from a running line boundary (GP_T256, the line period in 1/256
# cycles; GP_ROW_LINES lines a row, GP_ROWS rows), columns from a shift (GP_SHIFT, from
# 1/256 cycles into the line; GP_COLS). The counted frame ends just as the next anchor
# comes, so passes chain: one per two frames, up to GP_PASSES. Interrupts are on while
# it waits and off from GP_WATCH to the last row, and around each access through the
# scaler's select byte. Cells are 4 bytes (sum, count), row by row from GRID_AT.
# Argument bit 0 clears the grid; bit 1 writes each cell's mean bin x 8 (255 where
# nothing was counted) as one byte per cell at GRID_OUT. Each run adds 1 to GRID_SEQ.
# The answer: CYCLES = the mask of bins taken, SUM = passes, REPLY = GRID_* flags.
GRID = 25
GRID_AT, GRID_BYTES = ram.WORK.at, ram.WORK.size
# each pass's dips (~73 a pass), anchor-relative
GRID_REF_LOG, GRID_REF_END = ram.SLOTS.at, ram.SLOTS.end
GRID_OUT = GRID_REF_LOG
GRID_PARAMS = ram.CONTROL.at
GP_K, GP_REF, GP_THR, GP_REF_END, GP_T256, GP_O256 = 0, 4, 8, 12, 16, 20
GP_LIMIT, GP_SHIFT, GP_COLS, GP_ROW_LINES, GP_ROWS = 24, 28, 32, 36, 40
GP_O_PER_BIN, GP_MIN_TOTAL, GP_MASK, GP_PASSES, GP_WATCH = 44, 48, 52, 56, 60
GRID_SEQ = GRID_PARAMS + 0xF8
# Auto mode: GRID_AUTO = AUTO_MAGIC | n runs GRID (cleared, no mean) every 2**n passes, with
# the parameters in place, and leaves the mailbox alone; with AUTO_EVENTS set it runs EVENTS
# instead. Any other value is off. RAM keeps the word through a soft power cycle (hp_m27f.mailbox,
# FAR_TICK), not through a cut of the power; the far image turns it off when it first runs. Auto
# writes no mean, so it writes nothing from GRID_REF_END up.
GRID_AUTO, AUTO_MAGIC = GRID_PARAMS + 0xFC, 0xA17E0000
AUTO_EVENTS = 0x20  # above the rate's five bits
GRID_CLEAR, GRID_MEAN, GRID_AUTO_RUN = 1, 2, 0x40
GRID_READY, GRID_DONE, GRID_TIMED, GRID_NO_REF, GRID_PASSES = 1, 2, 4, 8, 16
GRID_K_MAX = 8
GRID_WAIT = 0x1000000  # cycles a wait for ready may take (~49 ms, three frames at 75 Hz)
GRID_STATE = 80  # SCRATCH offsets 80-127: see grid_source
GRID_SLOTS = SCRATCH + 128  # per bin read this pass: bus address, last value, bin number
GRID_TOTALS = SCRATCH + 192  # the last frame's 32 bin totals
# EVENTS is GRID's capture with the per-round geometry taken out: the same anchor, bin plan,
# dips and fitted origin (GP_O256 moves it, so a window can start at any line), then each
# round reads the clock and the K bins and logs every rise inside the window as one word:
# (cycles since the origin << 9 | bin << 4 | increment); a rise of more than EVENT_INC_MAX (a
# stall between two reads) as several words of the same time. The window is GP_ROWS x
# GP_ROW_LINES lines from the origin (cut at GP_LIMIT); GP_COLS and GP_SHIFT are not used.
# Passes append; argument bit 0 (GRID_CLEAR) starts the log again. Words go from EVENTS_AT up
# to EVENTS_AT + EVENTS_BYTES; EVENTS_END holds the address after the last one. A rise is
# logged at the round that saw it: up to one round late, and slot j is read about j register
# reads after the clock (~39 cycles a slot, measured), which the computer corrects from the bin
# order. GRID and EVENTS keep which one runs at SCRATCH + GRID_COMMAND, so after the origin
# fit each goes on to its own counting.
# EVENTS can also write scaler bytes on a schedule while it logs, to test what a register does
# at a known place in the raster: GP_WRITES entries (at most EV_WRITES_MAX; more is refused) of
# 16 bytes from EV_WRITE_AT: the first write's time since the origin and the step between
# writes (both 1/256 cycles, so a step of GP_T256 writes once a line), the number of writes,
# and the byte (sub-bank << 24 | (bus offset of the byte in bank 0x102F) << 8 | value). A
# round whose time is at or past an entry's next write makes it (so a write is up to one round
# late), with interrupts off and the select byte put back to the bins, and logs a word with
# increment 0 and the entry's number as the bin. Each pass runs the schedule from the start
# (counts done at EV_WRITE_AT + EV_DONE). A round costs no more than without writes: r25 holds
# the next thing due since the origin (a write, or the window's end, kept at SCRATCH +
# EV_WINDOW_END), one compare a round; the scan that finds it runs first before the window
# (rounds are ~68 cycles; a separate check made them ~80, measured).
EVENTS = 26
assert EVENTS == GRID + 1  # auto picks one by adding the AUTO_EVENTS bit to GRID
GP_WRITES = 64
EV_WRITE_AT, EV_WRITES_MAX, EV_WRITE_BYTES, EV_DONE = GRID_PARAMS + 68, 4, 16, 64
EV_WINDOW_END = 68  # SCRATCH offset
# Between the origin's fit and its window EVENTS waits with interrupts on and the firmware's select
# byte back (reading only the tick timer), and locks the bins EV_LOCK_AHEAD cycles before the window:
# a look low on the screen kept interrupts off for up to ~13 ms, and the firmware's millisecond count
# loses a tick for every millisecond they are off. Rounds before the window only
# update each bin's last value, so nothing counted while waiting is logged.
EV_LOCK_AHEAD = 32000  # cycles (~8 lines, ~93 us before the window): bg.addi's signed 16 bits
assert EV_LOCK_AHEAD < 1 << 15
EVENTS_AT, EVENTS_BYTES = GRID_AT, GRID_REF_LOG - GRID_AT
EVENTS_END = GRID_PARAMS + 0xF4
EVENT_TIME_SHIFT, EVENT_BIN_SHIFT = 9, 4
EVENT_INC_MAX = (
    1 << EVENT_BIN_SHIFT
) - 1  # a larger rise is logged as several words, this much each and the rest
GRID_COMMAND = 64  # SCRATCH offset: GRID or EVENTS

# ---- PROFILE

# PROFILE (27) measures how much of the CPU the firmware uses while it runs normally: over
# CYCLES passes of the main loop it times the firmware's own work between one pass's exit
# from the stub and the next pass's entry, and on each pass it spins REPLY x 16 cycles (a
# stand-in for work of ours; 0 for none). A time is MS_COUNTER (the firmware's millisecond
# count, kept by its tick callback 0x47E7B) x the tick timer's period + TICK_COUNT, so
# passes longer than the timer's period are timed right. Argument 1 starts a run (the
# stub sets it back to 0 and keeps the command set); each pass after adds to the header at
# PROFILE_AT and logs (millisecond count, cycles) for every firmware stretch over SUM x 16
# cycles, from PROFILE_LOG up to PROFILE_END; the last pass answers cycles = passes, sum =
# the longest stretch. Header words: remaining passes, last exit time, spin cycles, passes,
# firmware cycles / 16 summed, longest stretch, threshold, log pointer, spin loop turns,
# spin cycles / 16 summed, the millisecond count at the start and at the last pass.
PROFILE = 27
PROFILE_AT = ram.WORK.at
PROFILE_LOG = PROFILE_AT + 48
PROFILE_END = ram.STATICS.at

# ---- COMPACT

# COMPACT (29) rewrites EVENTS' finished log (EVENTS_AT to the address at EVENTS_END) in bytes
# from COMPACT_AT, so the computer reads ~1 byte an event instead of 4: an event of one count of the
# argument's bin 1-254 cycles after the one before is that number of cycles; anything else (a
# stall's several words, another bin, a scheduled write, a pass's restart, a longer gap) is
# 0xFF then the word as logged. It stops when the next escape would pass COMPACT_END and answers
# cycles = bytes written, sum = words read (the computer checks that against the log's length).
COMPACT = 29
COMPACT_AT, COMPACT_END = ram.SLOTS.at, ram.STATICS.at
COMPACT_ESCAPE = 0xFF


# ---- their assembly


def auto_source(lo: int) -> str:
    """Auto mode, first on every pass: GRID or EVENTS every 2**n passes. lo: the pass count's offset from r23."""
    return f"""        bg.movhi r25, {split(GRID_AUTO)[0]:#x}
        bg.lwz r25, {split(GRID_AUTO)[1]}(r25)
        bn.srli r26, r25, 16
        bg.ori r27, r0, {AUTO_MAGIC >> 16:#x}
        bg.bne r26, r27, far_tick
        bg.andi r26, r25, 31
        bt.movi r27, 1
        bn.sll r27, r27, r26
        bt.addi r27, -1
        bg.lhz r26, {lo}(r23)
        bn.and r26, r26, r27
        bg.bnei r26, 0, far_tick
        bn.srli r24, r25, {AUTO_EVENTS.bit_length() - 1}
        bg.andi r24, r24, 1
        bg.addi r24, r24, {GRID}
        bg.ori r25, r0, {GRID_CLEAR | GRID_AUTO_RUN}
        bg.j grid
"""


def profile_source(mhi: int) -> str:
    """PROFILE on each pass of a run. mhi: the mailbox's bus high half."""
    return f"""    profile:
        bg.movhi r2, {PROFILE_AT >> 16:#x}
        bg.ori r2, r2, {PROFILE_AT & 0xFFFF:#x}
        bg.movhi r28, {MS_COUNTER >> 16:#x}
        bg.ori r29, r0, {TIMER_MODE:#x}
        bg.mfspr r29, r29, 0x0
        bn.slli r29, r29, 4
        bn.srli r29, r29, 4
    prof_now:
        bg.lwz r27, {MS_COUNTER & 0xFFFF}(r28)
        bg.ori r24, r0, {TICK_COUNT:#x}
        bg.mfspr r26, r24, 0x0
        bg.lwz r24, {MS_COUNTER & 0xFFFF}(r28)
        bg.bne r24, r27, prof_now
        bn.mul r24, r27, r29
        bn.add r26, r26, r24
        bg.bnei r25, 0, prof_start
        bg.sw 44(r2), r27
        bg.lwz r28, 4(r2)
        bn.sub r28, r26, r28
        bg.lwz r24, 12(r2)
        bt.addi r24, 1
        bg.sw 12(r2), r24
        bn.srli r24, r28, 4
        bg.lwz r25, 16(r2)
        bn.add r25, r25, r24
        bg.sw 16(r2), r25
        bg.lwz r24, 20(r2)
        bg.bleu r28, r24, prof_thr
        bg.sw 20(r2), r28
    prof_thr:
        bg.lwz r24, 24(r2)
        bg.bleu r28, r24, prof_spin
        bg.lwz r24, 28(r2)
        bg.movhi r25, {PROFILE_END >> 16:#x}
        bg.ori r25, r25, {PROFILE_END & 0xFFFF:#x}
        bg.bleu r25, r24, prof_spin
        bg.sw 0(r24), r27
        bg.sw 4(r24), r28
        bt.addi r24, 8
        bg.sw 28(r2), r24
    prof_spin:
        bg.lwz r25, 8(r2)
        bg.movhi r30, 0
        bg.lwz r31, 32(r2)
        bg.ori r24, r0, {TICK_COUNT:#x}
        bg.mfspr r27, r24, 0x0
    prof_loop:
        bg.mfspr r28, r24, 0x0
        bn.sub r23, r28, r27
        bg.bles r0, r23, prof_fwd
        bn.add r23, r23, r29
    prof_fwd:
        bn.add r30, r30, r23
        bt.mov r27, r28
        bt.addi r31, 1
        bg.bgtu r25, r30, prof_loop
        bg.sw 32(r2), r31
        bn.srli r24, r30, 4
        bg.lwz r25, 36(r2)
        bn.add r25, r25, r24
        bg.sw 36(r2), r25
        bn.add r26, r26, r30
        bg.sw 4(r2), r26
        bg.movhi r23, {mhi:#x}
        bg.lwz r25, 0(r2)
        bt.addi r25, -1
        bg.sw 0(r2), r25
        bg.bnei r25, 0, done
        bg.lwz r30, 12(r2)
        bg.lwz r31, 20(r2)
        bg.j results
"""


def profile_start_source() -> str:
    """PROFILE when it is asked."""
    cyc_lo, cyc_hi = (_low(r) for r in CYCLES)
    reply, sum_lo, arg = _low(REPLY), _low(SUM), _low(MAILBOX + 1)
    return f"""    prof_start:
        bg.lhz r25, {cyc_lo}(r23)
        bg.lhz r24, {cyc_hi}(r23)
        bn.slli r24, r24, 16
        bn.or r25, r25, r24
        bg.beqi r25, 0, finish
        bg.sw 0(r2), r25
        bg.sw 4(r2), r26
        bg.lhz r24, {reply}(r23)
        bn.slli r24, r24, 4
        bg.sw 8(r2), r24
        bg.sw 12(r2), r0
        bg.sw 16(r2), r0
        bg.sw 20(r2), r0
        bg.lhz r24, {sum_lo}(r23)
        bn.slli r24, r24, 4
        bg.sw 24(r2), r24
        bg.ori r24, r2, {PROFILE_LOG - PROFILE_AT}
        bg.sw 28(r2), r24
        bg.sw 32(r2), r0
        bg.sw 36(r2), r0
        bg.sw 40(r2), r27
        bg.sw 44(r2), r27
        bg.sb {arg}(r23), r0
        bg.j done
"""


def compact_source() -> str:
    return f"""    compact:
        bg.movhi r26, {EVENTS_AT >> 16:#x}
        bg.ori r26, r26, {EVENTS_AT & 0xFFFF:#x}
        bg.movhi r27, {EVENTS_END >> 16:#x}
        bg.ori r27, r27, {EVENTS_END & 0xFFFF:#x}
        bg.lwz r27, 0(r27)
        bg.movhi r2, {COMPACT_AT >> 16:#x}
        bg.ori r2, r2, {COMPACT_AT & 0xFFFF:#x}
        bg.movhi r29, 0
        bg.movhi r31, 0
        bn.slli r25, r25, {EVENT_BIN_SHIFT}
        bg.ori r25, r25, 1
    cp_word:
        bg.bleu r27, r26, cp_done
        bg.movhi r24, {COMPACT_END >> 16:#x}
        bg.ori r24, r24, {(COMPACT_END - 5) & 0xFFFF:#x}
        bg.bgtu r2, r24, cp_done
        bg.lwz r28, 0(r26)
        bt.addi r26, 4
        bt.addi r31, 1
        bn.srli r24, r28, {EVENT_TIME_SHIFT}
        bn.sub r30, r24, r29
        bt.mov r29, r24
        bg.andi r24, r28, {(1 << EVENT_TIME_SHIFT) - 1}
        bg.bne r24, r25, cp_escape
        bg.beqi r30, 0, cp_escape
        bg.ori r24, r0, {COMPACT_ESCAPE - 1}
        bg.bgtu r30, r24, cp_escape
        bg.sb 0(r2), r30
        bt.addi r2, 1
        bg.j cp_word
    cp_escape:
        bg.ori r24, r0, {COMPACT_ESCAPE}
        bg.sb 0(r2), r24
        bg.sb 1(r2), r28
        bn.srli r24, r28, 8
        bg.sb 2(r2), r24
        bn.srli r24, r28, 16
        bg.sb 3(r2), r24
        bn.srli r24, r28, 24
        bg.sb 4(r2), r24
        bt.addi r2, 5
        bg.j cp_word
    cp_done:
        bg.movhi r24, {COMPACT_AT >> 16:#x}
        bg.ori r24, r24, {COMPACT_AT & 0xFFFF:#x}
        bn.sub r30, r2, r24
        bg.j results
"""


def grid_source(mhi: int) -> str:
    """GRID's code (see its constants). r23 and r29 keep the unwrapped clock (time =
    raw count + r23; r29 the last raw count), `g_now` reads it. Scratch, from +80: SR,
    select byte, timer period, the caller's r9, lines into the row, the grid's end, bins
    taken, bins this pass, passes, flags, the argument, the last dip."""
    scr = SCRATCH & 0xFFFF
    sel, hist_ctl = _low(SCALER_SELECT), _low(SCALER_SELECT + HIST_CONTROL[1])
    ph, pl = split(GRID_PARAMS)
    s = scr + GRID_STATE
    bins_bus = riu.bus_address(SCALER_SELECT + HIST_BINS[1])

    def p(reg: str, off: int) -> str:  # load a parameter word
        return f"bg.movhi {reg}, {ph:#x}\n        bg.lwz {reg}, {pl + off}({reg})"

    def word(reg: str, value: int) -> str:
        return f"bg.movhi {reg}, {value >> 16:#x}\n        bg.ori {reg}, {reg}, {value & 0xFFFF:#x}"

    scr_hi = f"bg.movhi r2, {SCRATCH >> 16:#x}"
    ints_off = f"""{scr_hi}
        bg.lwz r2, {s}(r2)
        bg.andi r2, r2, {0xFFFF & ~SR_INTERRUPTS:#x}
        bg.mtspr r0, r2, {SR:#x}"""
    ints_on = f"""{scr_hi}
        bg.lwz r2, {s}(r2)
        bg.mtspr r0, r2, {SR:#x}"""

    def select(sub: int | str) -> str:  # r27 = the mailbox's bus high half after this
        value = f"bg.ori r28, r0, {sub}" if isinstance(sub, int) else f"bt.mov r28, {sub}"
        return f"""bg.movhi r27, {mhi:#x}
        {value}
        bg.sb {sel}(r27), r28"""

    clear_done = "\n        ".join(  # each schedule entry's count of writes done
        f"bg.sw {EV_WRITE_BYTES * i}(r27), r0" for i in range(EV_WRITES_MAX)
    )
    restore_select = f"""bg.movhi r27, {mhi:#x}
        {scr_hi}
        bg.lwz r28, {s + 4}(r2)
        bg.sb {sel}(r27), r28"""
    rearm = f"""bg.lbz r31, {hist_ctl}(r27)
        bg.andi r30, r31, 0xFB
        bg.sb {hist_ctl}(r27), r30
        bg.ori r30, r31, 4
        bg.sb {hist_ctl}(r27), r30"""

    return f"""
    grid:
        {scr_hi}
        bg.sw {scr + GRID_COMMAND}(r2), r24
        bg.sw {s + 12}(r2), r9
        bg.sw {s + 40}(r2), r25
        bg.sw {s + 24}(r2), r0
        bg.sw {s + 32}(r2), r0
        bg.sw {s + 36}(r2), r0
        bg.sw {s + 44}(r2), r0
        {p("r26", GP_K)}
        bg.beqi r26, 0, grid_refuse
        bg.ori r27, r0, {GRID_K_MAX}
        bg.bgtu r26, r27, grid_refuse
        {p("r26", GP_WRITES)}
        bg.ori r27, r0, {EV_WRITES_MAX}
        bg.bgtu r26, r27, grid_refuse
        {p("r26", GP_ROWS)}
        {p("r27", GP_COLS)}
        bn.mul r26, r26, r27
        bg.beqi r26, 0, grid_refuse
        bn.slli r26, r26, 2
        bg.ori r27, r0, {GRID_BYTES}
        bg.bgtu r26, r27, grid_refuse
        {word("r27", GRID_AT)}
        bn.add r26, r26, r27
        bg.sw {s + 20}(r2), r26
        {p("r29", GP_REF)}
        bg.andi r30, r29, 1
        bg.bnei r30, 0, grid_refuse
        bg.andi r30, r25, {GRID_CLEAR}
        bg.beqi r30, 0, grid_setup
        {word("r30", EVENTS_AT)}
        {word("r31", EVENTS_END)}
        bg.sw 0(r31), r30
    grid_zero:
        bt.addi r26, -4
        bg.sw 0(r26), r0
        bg.bne r26, r27, grid_zero
    grid_setup:
        bg.ori r30, r0, {TIMER_MODE:#x}
        bg.mfspr r31, r30, 0x0
        bg.movhi r30, 0x0fff
        bg.ori r30, r30, 0xffff
        bn.and r31, r31, r30
        bg.sw {s + 8}(r2), r31
        bg.mfspr r31, r0, {SR:#x}
        bg.sw {s}(r2), r31
        bg.movhi r27, {mhi:#x}
        bg.lbz r28, {sel}(r27)
        bg.sw {s + 4}(r2), r28
        bg.ori r30, r0, {TICK_COUNT:#x}
        bg.mfspr r29, r30, 0x0
        bn.sub r23, r0, r29
        bg.ori r28, r0, {HIST_CONTROL[0]}
        bg.jal g_lock
        {rearm}
        bg.jal g_free
        bg.movhi r26, 0
        bg.j grid_deadline
    grid_pass:
        bg.ori r26, r0, 8
    grid_deadline:
        bg.jal g_now
        {word("r24", GRID_WAIT)}
        bn.add r24, r24, r30
    grid_wait:
        bg.ori r28, r0, {HIST_CONTROL[0]}
        bg.jal g_lock
        bg.lbz r31, {hist_ctl}(r27)
        bg.andi r31, r31, 8
        bg.beq r31, r26, grid_waited
        bg.jal g_free
        bg.jal g_now
        bg.bgtu r30, r24, grid_late
        bg.j grid_wait
    grid_waited:
        bg.bnei r26, 0, grid_anchor
        bg.jal g_free
        bg.ori r26, r0, 8
        bg.j grid_deadline
    grid_anchor:
        bg.jal g_now
        bn.sub r23, r23, r30
        {select(HIST_BINS[0])}
        {word("r26", bins_bus)}
        {word("r31", GRID_TOTALS)}
        bg.ori r28, r0, 32
    grid_total:
        bg.lhz r9, 0(r26)
        bg.sh 0(r31), r9
        bt.addi r26, 4
        bt.addi r31, 2
        bt.addi r28, -1
        bg.bnei r28, 0, grid_total
        {select(HIST_CONTROL[0])}
        {rearm}
        bg.jal g_free
        bg.lwz r27, {s + 24}(r2)
        {p("r28", GP_MASK)}
        {p("r31", GP_MIN_TOTAL)}
        {word("r24", GRID_SLOTS)}
        bg.movhi r25, 0
        bg.movhi r26, 0
    plan:
        {p("r30", GP_K)}
        bg.beq r25, r30, plan_end
        bt.movi r30, 1
        bn.sll r30, r30, r26
        bn.and r9, r27, r30
        bg.bnei r9, 0, plan_skip
        bg.beqi r28, 0, plan_any
        bn.and r9, r28, r30
        bg.beqi r9, 0, plan_skip
    plan_any:
        {word("r9", GRID_TOTALS)}
        bn.slli r2, r26, 1
        bn.add r9, r9, r2
        bg.lhz r9, 0(r9)
        bg.bgtu r31, r9, plan_skip
        bn.or r27, r27, r30
        {word("r9", bins_bus)}
        bn.slli r2, r26, 2
        bn.add r9, r9, r2
        bg.sw 0(r24), r9
        bg.sh 6(r24), r26
        bt.addi r24, 8
        bt.addi r25, 1
    plan_skip:
        bt.addi r26, 1
        bg.ori r30, r0, 32
        bg.bne r26, r30, plan
    plan_end:
        {scr_hi}
        bg.sw {s + 24}(r2), r27
        bg.sw {s + 28}(r2), r25
        bg.ori r30, r0, {GRID_READY | GRID_DONE}
        bg.beqi r25, 0, grid_flag
        {p("r28", GP_WATCH)}
    grid_watch:
        bg.jal g_now
        bg.bgtu r28, r30, grid_watch
        {p("r24", GP_REF)}
        bn.srli r28, r24, 24
        bg.jal g_lock
        bt.mov r28, r24
        bg.movhi r26, 0x7f
        bg.ori r26, r26, 0xffff
        bn.and r26, r28, r26
        bn.slli r26, r26, 1
        bg.movhi r9, {riu.RIU_BASE >> 16:#x}
        bn.add r26, r26, r9
        {word("r27", GRID_REF_LOG)}
        bg.movhi r24, 0
        bg.movhi r25, 0
        {p("r28", GP_REF_END)}
        {p("r31", GP_THR)}
    ref_loop:
        bg.jal g_now
        bg.bgtu r30, r28, ref_done
        bg.lhz r9, 0(r26)
        bg.bgtu r31, r9, ref_low
        bg.movhi r24, 0
        bg.j ref_loop
    ref_low:
        bg.bnei r24, 0, ref_loop
        bt.movi r24, 1
        bt.mov r25, r30
        {word("r9", GRID_REF_END)}
        bg.bleu r9, r27, ref_loop
        bg.sw 0(r27), r30
        bt.addi r27, 4
        bg.j ref_loop
    ref_done:
        {scr_hi}
        bg.sw {s + 44}(r2), r25
        bg.ori r30, r0, {GRID_READY | GRID_NO_REF}
        bg.beqi r25, 0, grid_flag
        {word("r26", GRID_REF_LOG)}
        bg.lwz r31, 0(r26)
        {p("r28", GP_T256)}
        bg.movhi r24, 0
        bg.movhi r9, 0
        bg.movhi r30, 0
    fit:
        bg.lwz r25, 0(r26)
        bn.sub r25, r25, r31
        bn.slli r25, r25, 8
        bn.sub r25, r25, r9
        bn.srai r2, r28, 1
    fit_miss:
        bg.bles r25, r2, fit_add
        bn.sub r25, r25, r28
        bn.add r9, r9, r28
        bg.j fit_miss
    fit_add:
        bn.add r24, r24, r25
        bn.add r9, r9, r28
        bt.addi r30, 1
        bt.addi r26, 4
        bg.bne r26, r27, fit
        bn.div r24, r24, r30
        bn.sub r9, r9, r28
        bn.add r24, r24, r9
        bn.slli r31, r31, 8
        bn.add r24, r24, r31
        {scr_hi}
        {select(HIST_BINS[0])}
        {p("r28", GP_O256)}
        bn.add r24, r24, r28
        {p("r28", GP_O_PER_BIN)}
        bg.lwz r9, {s + 28}(r2)
        bt.addi r9, -1
        bn.mul r28, r28, r9
        bn.add r24, r24, r28
        {word("r31", GRID_SLOTS)}
        bg.lwz r28, {s + 28}(r2)
    grid_prev:
        bg.lwz r30, 0(r31)
        bg.lhz r9, 0(r30)
        bg.sh 4(r31), r9
        bt.addi r31, 8
        bt.addi r28, -1
        bg.bnei r28, 0, grid_prev
        {scr_hi}
        bg.lwz r28, {scr + GRID_COMMAND}(r2)
        bg.ori r9, r0, {EVENTS}
        bg.beq r28, r9, ev_start
        {word("r25", GRID_AT)}
        bg.sw {s + 16}(r2), r0
    grid_round:
        bg.jal g_now
        {p("r28", GP_LIMIT)}
        bg.bgtu r30, r28, grid_timed
        bn.slli r30, r30, 8
    grid_line:
        {p("r28", GP_T256)}
        bn.add r9, r24, r28
        bg.bgtu r9, r30, grid_cell
        bt.mov r24, r9
        {scr_hi}
        bg.lwz r9, {s + 16}(r2)
        bt.addi r9, 1
        {p("r28", GP_ROW_LINES)}
        bg.bne r9, r28, grid_same_row
        bg.movhi r9, 0
        {p("r28", GP_COLS)}
        bn.slli r28, r28, 2
        bn.add r25, r25, r28
        bg.lwz r28, {s + 20}(r2)
        bg.bleu r28, r25, grid_pass_end
    grid_same_row:
        bg.sw {s + 16}(r2), r9
        bg.j grid_line
    grid_cell:
        bg.movhi r26, 0
        bg.bgtu r24, r30, grid_bins
        bn.sub r9, r30, r24
        {p("r28", GP_SHIFT)}
        bn.srl r9, r9, r28
        {p("r28", GP_COLS)}
        bg.bleu r28, r9, grid_bins
        bn.slli r9, r9, 2
        bn.add r26, r25, r9
    grid_bins:
        {word("r31", GRID_SLOTS)}
        {scr_hi}
        bg.lwz r28, {s + 28}(r2)
    grid_k:
        bg.lwz r30, 0(r31)
        bg.lhz r9, 0(r30)
        bg.lhz r2, 4(r31)
        bg.beq r9, r2, grid_next
        bg.sh 4(r31), r9
        bg.bgtu r2, r9, grid_next
        bg.beqi r26, 0, grid_next
        bn.sub r2, r9, r2
        bg.lhz r27, 2(r26)
        bn.add r27, r27, r2
        bg.sh 2(r26), r27
        bg.lhz r27, 6(r31)
        bn.mul r2, r2, r27
        bg.lhz r27, 0(r26)
        bn.add r27, r27, r2
        bg.sh 0(r26), r27
    grid_next:
        bt.addi r31, 8
        bt.addi r28, -1
        bg.bnei r28, 0, grid_k
        bg.j grid_round
    ev_start:
        bn.srli r24, r24, 8
        bg.jal g_free
    ev_wait:
        bg.jal g_now
        bn.sub r30, r30, r24
        bg.addi r30, r30, {EV_LOCK_AHEAD}
        bg.bgts r0, r30, ev_wait
        bg.ori r28, r0, {HIST_BINS[0]}
        bg.jal g_lock
        {p("r25", GP_ROWS)}
        {p("r28", GP_ROW_LINES)}
        bn.mul r25, r25, r28
        {p("r28", GP_T256)}
        bn.mul r25, r25, r28
        bn.srli r25, r25, 8
        bn.add r25, r25, r24
        {p("r28", GP_LIMIT)}
        bg.bleu r25, r28, ev_window
        bt.mov r25, r28
    ev_window:
        bn.sub r25, r25, r24
        {scr_hi}
        bg.sw {scr + EV_WINDOW_END}(r2), r25
        {word("r27", EV_WRITE_AT + EV_DONE)}
        {clear_done}
        {word("r27", EVENTS_END)}
        bg.lwz r26, 0(r27)
        bg.movhi r30, 0xFFFF
        bg.ori r30, r30, 0xFFFF
        bg.j ev_due_scan
    ev_round:
        bg.jal g_now
        bn.sub r30, r30, r24
        bg.bles r25, r30, ev_due_scan
    ev_slots:
        {word("r31", GRID_SLOTS)}
        {scr_hi}
        bg.lwz r28, {s + 28}(r2)
    ev_k:
        bg.lwz r9, 0(r31)
        bg.lhz r9, 0(r9)
        bg.lhz r2, 4(r31)
        bg.beq r9, r2, ev_next
        bg.sh 4(r31), r9
        bg.bgtu r2, r9, ev_next
        bg.bgts r0, r30, ev_next
        bg.bleu r27, r26, ev_next
        bn.sub r2, r9, r2
        bg.bgtui r2, {EVENT_INC_MAX}, ev_split
    ev_last:
        bn.slli r9, r30, {EVENT_TIME_SHIFT}
        bn.or r2, r2, r9
        bg.lhz r9, 6(r31)
        bn.slli r9, r9, {EVENT_BIN_SHIFT}
        bn.or r2, r2, r9
        bg.sw 0(r26), r2
        bt.addi r26, 4
    ev_next:
        bt.addi r31, 8
        bt.addi r28, -1
        bg.bnei r28, 0, ev_k
        bg.j ev_round
    ev_split:
        bg.lhz r9, 6(r31)
        bn.slli r9, r9, {EVENT_BIN_SHIFT}
        bn.slli r30, r30, {EVENT_TIME_SHIFT}
        bn.or r9, r9, r30
        bn.srli r30, r30, {EVENT_TIME_SHIFT}
        bt.addi r9, {EVENT_INC_MAX}
    ev_split_word:
        bg.sw 0(r26), r9
        bt.addi r26, 4
        bt.addi r2, -{EVENT_INC_MAX}
        bg.bleu r27, r26, ev_next
        bg.bgtui r2, {EVENT_INC_MAX}, ev_split_word
        bg.j ev_last
    ev_due_scan:
        {scr_hi}
        bg.lwz r25, {scr + EV_WINDOW_END}(r2)
        bg.bles r25, r30, ev_end
        {p("r28", GP_WRITES)}
        {word("r9", EV_WRITE_AT)}
        bg.beqi r28, 0, ev_due_end
    ev_due:
        bg.lwz r27, {EV_DONE}(r9)
        bg.lwz r2, 8(r9)
        bg.bleu r2, r27, ev_due_next
        bg.lwz r2, 4(r9)
        bn.mul r2, r2, r27
        bg.lwz r27, 0(r9)
        bn.add r2, r2, r27
        bn.srli r2, r2, 8
        bg.bgts r2, r30, ev_due_min
        bg.lwz r27, 12(r9)
        bg.movhi r31, {mhi:#x}
        bn.srli r2, r27, 24
        bg.sb {sel}(r31), r2
        bn.srli r2, r27, 8
        bg.andi r2, r2, 0x1FF
        bn.add r2, r2, r31
        bg.sb {sel}(r2), r27
        bg.ori r2, r0, {HIST_BINS[0]}
        bg.sb {sel}(r31), r2
        bg.lwz r27, {EV_DONE}(r9)
        bt.addi r27, 1
        bg.sw {EV_DONE}(r9), r27
        {word("r27", EVENTS_AT + EVENTS_BYTES)}
        bg.bleu r27, r26, ev_due
        {word("r2", EV_WRITE_AT)}
        bn.sub r2, r9, r2
        bn.slli r27, r30, {EVENT_TIME_SHIFT}
        bn.or r2, r2, r27
        bg.sw 0(r26), r2
        bt.addi r26, 4
        bg.j ev_due
    ev_due_min:
        bg.bles r25, r2, ev_due_next
        bt.mov r25, r2
    ev_due_next:
        bg.addi r9, r9, {EV_WRITE_BYTES}
        bt.addi r28, -1
        bg.bnei r28, 0, ev_due
    ev_due_end:
        {word("r27", EVENTS_AT + EVENTS_BYTES)}
        bg.bgts r0, r30, ev_round
        bg.j ev_slots
    ev_end:
        {word("r27", EVENTS_END)}
        bg.sw 0(r27), r26
    grid_pass_end:
        bg.jal g_free
        bg.lwz r9, {s + 32}(r2)
        bt.addi r9, 1
        bg.sw {s + 32}(r2), r9
        {p("r28", GP_PASSES)}
        bg.bgtu r28, r9, grid_pass
        bg.ori r30, r0, {GRID_READY | GRID_PASSES}
        bg.j grid_flag
    g_now:
        bg.ori r30, r0, {TICK_COUNT:#x}
        bg.mfspr r30, r30, 0x0
        bg.bleu r29, r30, g_now_same
        {scr_hi}
        bg.lwz r2, {s + 8}(r2)
        bn.add r23, r23, r2
    g_now_same:
        bt.mov r29, r30
        bn.add r30, r30, r23
        bt.jr r9
    g_lock:
        {ints_off}
        bg.movhi r27, {mhi:#x}
        bg.sb {sel}(r27), r28
        {scr_hi}
        bt.jr r9
    g_free:
        {ints_off}
        {restore_select}
        {ints_on}
        {scr_hi}
        bt.jr r9
    grid_late:
        bg.ori r30, r0, 0
        bg.j grid_flag
    grid_timed:
        bg.ori r30, r0, {GRID_READY | GRID_TIMED}
    grid_flag:
        {scr_hi}
        bg.lwz r31, {s + 36}(r2)
        bn.or r31, r31, r30
        bg.sw {s + 36}(r2), r31
        bg.jal g_free
        bg.lwz r27, {s + 40}(r2)
        bg.andi r27, r27, {GRID_MEAN}
        bg.beqi r27, 0, grid_seq
        {word("r26", GRID_AT)}
        {word("r27", GRID_OUT)}
        bg.lwz r28, {s + 20}(r2)
    grid_mean:
        bg.lhz r29, 2(r26)
        bg.ori r30, r0, 255
        bg.beqi r29, 0, grid_put
        bg.lhz r30, 0(r26)
        bn.slli r30, r30, 3
        bn.divu r30, r30, r29
    grid_put:
        bg.sb 0(r27), r30
        bt.addi r26, 4
        bt.addi r27, 1
        bg.bne r26, r28, grid_mean
    grid_seq:
        {word("r26", GRID_SEQ)}
        bg.lwz r27, 0(r26)
        bt.addi r27, 1
        bg.sw 0(r26), r27
        bg.movhi r23, {mhi:#x}
        bg.lwz r30, {s + 24}(r2)
        bg.lwz r31, {s + 36}(r2)
        bn.slli r31, r31, 16
        bg.lwz r27, {s + 32}(r2)
        bn.or r31, r31, r27
        bg.lwz r9, {s + 12}(r2)
        bg.lwz r27, {s + 40}(r2)
        bg.andi r27, r27, {GRID_AUTO_RUN}
        bg.bnei r27, 0, done
        bg.j results
    grid_refuse:
        bg.lwz r9, {s + 12}(r2)
        bg.movhi r23, {mhi:#x}
        bg.andi r27, r25, {GRID_AUTO_RUN}
        bg.bnei r27, 0, done
        bg.j finish
"""
