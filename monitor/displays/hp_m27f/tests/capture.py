"""The stub's commands the worlds do not use (hp_m27f.research, and PEEK2), asked and decoded: the computer's side
of tests/test_research.py."""

from dataclasses import astuple, dataclass

from mt9700 import riu, scaler

from hp_m27f import mailbox, research
from hp_m27f.mailbox import DONE, SPAN, answers, word
from hp_m27f.serdb import Read, Step, Wait, Write


def profile(passes: int, spin: int = 0, threshold: int = 0, ms: int = 60_000) -> list[Step]:
    """Time the firmware's own work over `passes` main-loop passes, spinning `spin` cycles
    of ours on each and logging every stretch of the firmware's over `threshold` cycles
    (both multiples of 16). Waits up to `ms` for the last pass; read the header and the
    log out with `read_out` from research.PROFILE_AT and decode them with `Profile.parse`."""
    if not 0 < passes < 1 << 32:
        raise ValueError("1 to 2**32 - 1 passes")
    for v in (spin, threshold):
        if v % 16 or not 0 <= v // 16 <= 0xFFFF:
            raise ValueError("spin and threshold are multiples of 16 below 2**20")
    return [
        *word(*mailbox.CYCLES, passes),
        *word(mailbox.SUM, mailbox.REPLY, (spin // 16) << 16 | threshold // 16),
        Write(mailbox.MAILBOX + 1, 1),
        Write(mailbox.MAILBOX, research.PROFILE),
        Wait(mailbox.MAILBOX, ms),
        Read(mailbox.MAILBOX, SPAN),
    ]


@dataclass(frozen=True)
class Profile:
    """What PROFILE leaves at research.PROFILE_AT: totals in cycles (sums kept in 16ths, so
    each pass's part is rounded down to a multiple of 16) and the long stretches."""

    remaining: int
    passes: int
    firmware: int  # cycles of the firmware's own work, summed
    longest: int
    threshold: int
    spin: int  # cycles spun a pass, as asked
    spun: int  # cycles spun in all
    turns: int  # spin loop turns
    ms_start: int
    ms_end: int
    long: tuple[tuple[int, int], ...]  # (millisecond count, cycles) of each long stretch

    HEADER = 48

    @classmethod
    def parse(cls, data: bytes) -> "Profile":
        w = [int.from_bytes(data[i : i + 4], "little") for i in range(0, cls.HEADER, 4)]
        n = (w[7] - research.PROFILE_LOG) // 8
        log = [
            (
                int.from_bytes(data[o : o + 4], "little"),
                int.from_bytes(data[o + 4 : o + 8], "little"),
            )
            for o in range(cls.HEADER, cls.HEADER + 8 * n, 8)
        ]
        return cls(
            w[0], w[3], w[4] * 16, w[5], w[6], w[2], w[9] * 16, w[8], w[10], w[11], tuple(log)
        )

    @property
    def entries(self) -> int:
        return len(self.long)


def compact(k: int) -> list[Step]:
    """Rewrite EVENTS' finished log on the chip a byte an event for bin k (research.COMPACT); read
    the answer's cycles bytes from research.COMPACT_AT and decode them with compact_log."""
    if not 0 <= k < 32:
        raise ValueError("a bin 0-31")
    return [Write(mailbox.MAILBOX + 1, k), Write(mailbox.MAILBOX, research.COMPACT), *DONE]


def compact_log(data: bytes, k: int) -> list[tuple[int, int, int]]:
    """EVENTS' log (as event_log gives it) from COMPACT's bytes for bin k."""
    words, t, i = [], 0, 0
    while i < len(data):
        b = data[i]
        if b == research.COMPACT_ESCAPE:
            w = int.from_bytes(data[i + 1 : i + 5], "little")
            t = w >> research.EVENT_TIME_SHIFT
            i += 5
        else:
            t += b
            w = t << research.EVENT_TIME_SHIFT | k << research.EVENT_BIN_SHIFT | 1
            i += 1
        words.append(w.to_bytes(4, "little"))
    return event_log(b"".join(words))


def peek2(addr: int | None = None) -> list[Step]:
    """Read 8 bytes at `addr`, or after the last PEEK2's if None (the answer: sum =
    the first word, cycles = the second)."""
    head = [] if addr is None else word(*mailbox.CYCLES, addr)
    return [
        *head,
        Write(mailbox.MAILBOX + 1, int(addr is None)),
        Write(mailbox.MAILBOX, mailbox.PEEK2),
        *DONE,
    ]


def read_out(addr: int, nbytes: int) -> list[Step]:
    """PEEK2 requests that read `nbytes` (rounded up to 8) from `addr`."""
    n = -(-nbytes // 8)
    return [*peek2(addr), *[s for _ in range(n - 1) for s in peek2()]]


def read_bytes(serdb_output: str) -> bytes:
    """The bytes a `read_out` script read, from `serdb run`'s output."""
    out = bytearray()
    for a in answers(serdb_output):
        if not a.done:
            raise ValueError("a PEEK2 went unanswered")
        out += a.sum.to_bytes(4, "little") + a.cycles.to_bytes(4, "little")
    return bytes(out)


@dataclass(frozen=True)
class GridParams:
    """GRID's parameter block (research.GRID_PARAMS, the GP_* offsets), in its order."""

    k: int  # bins read each round (1-GRID_K_MAX)
    ref: int  # the once-a-line dip register, the firmware's number
    thr: int  # below this, the dip
    ref_end: int  # cycles after the anchor: stop watching the dips
    t256: int  # the line period, 1/256 cycles
    o256: int  # last dip's start -> pixel (0, 0) of row 0, 1/256 cycles, for K = 1
    limit: int  # cycles after the anchor: give up on a pass
    shift: int  # 1/256 cycles into a line -> column
    cols: int
    row_lines: int
    rows: int
    o_per_bin: int  # added to o256 for each bin past the first, 1/256 cycles
    min_total: int  # a bin is taken only with at least this many counts in the last frame
    mask: int  # bins that may be taken (bit b = bin b); 0 = any
    passes: int  # at most this many passes
    watch: int  # cycles after the anchor: start watching the dips
    writes: int = 0  # EVENTS: scheduled scaler writes in place (EventWrite)

    def pack(self) -> bytes:
        return b"".join((w & 0xFFFFFFFF).to_bytes(4, "little") for w in astuple(self))


@dataclass
class EventWrite:
    """A scheduled scaler write for EVENTS: `count` writes of `value` to `offset` of
    sub-bank `sub`, the first `time256` and then every `step256` (1/256 cycles) after the
    origin. Up to research.EV_WRITES_MAX lie at research.EV_WRITE_AT; GridParams.writes says how many."""

    time256: int
    step256: int
    count: int
    sub: int
    offset: int
    value: int

    def pack(self) -> bytes:
        if not (0 <= self.offset <= 0xFF and 0 <= self.sub <= 0xFF and 0 <= self.value <= 0xFF):
            raise ValueError("a sub-bank, an offset and a value of one byte each")
        bus = riu.bus_address(scaler.SCALER_SELECT + self.offset) - riu.bus_address(
            scaler.SCALER_SELECT
        )
        byte = self.sub << 24 | bus << 8 | self.value
        return b"".join(
            w.to_bytes(4, "little") for w in (self.time256, self.step256, self.count, byte)
        )


def event_log(data: bytes) -> list[tuple[int, int, int]]:
    """EVENTS' log from the bytes read out: (cycles since the origin, bin, increment). An
    increment of 0 is a scheduled write, its bin the entry's number (`EventWrite`)."""
    words = [int.from_bytes(data[i : i + 4], "little") for i in range(0, len(data) - 3, 4)]
    bins = (1 << (research.EVENT_TIME_SHIFT - research.EVENT_BIN_SHIFT)) - 1
    return [
        (w >> research.EVENT_TIME_SHIFT, (w >> research.EVENT_BIN_SHIFT) & bins, w & 0xF)
        for w in words
    ]
