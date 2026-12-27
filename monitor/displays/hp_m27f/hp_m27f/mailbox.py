"""The mailbox between a computer and the stub (hp_m27f.stub): its registers and commands, the steps that ask, and the answers
decoded.

A request is `serdb run` steps: write the argument, then the command (the
stub acts on a nonzero command), wait for the stub to set the command back to 0,
then read the 12 mailbox bytes. Requests can follow each other in one script.
"""

import re
from dataclasses import dataclass

from aeon import spr

from . import ram
from .serdb import Read, Step, Wait, Write

# ---- the registers and the commands

# The stub's pass count, 16 bits: window 5's field +0x1E (low) and +0x1F, undecoded. The firmware never configures window 5, and
# none of its accesses with a resolved register touches the field (tests/test_patch.py). Measured over SERDB with window 5
# hidden: it read a steady 0, held each value written to it, and the firmware left it alone.
COUNTER = 0x101DBE

# The mailbox is fields of window 0. The firmware draws its no-signal box in that window (measured with the cable out; no call
# hp_m27f.usage can follow shows it), so a request made while the box is up may garble it: +0x10 and +0x12 say where a window's
# cells begin and how long its rows are. Measured over SERDB: +0x10-0x13 and +0x15-0x1C keep every bit written, unchanged after
# 5 s; +0x14, +0x1D and the position fields' high bytes keep only some bits.
MAILBOX = 0x101D10  # command (the computer's; 0 = none); +1 argument (the computer's)
REPLY = 0x101D12  # 16 bits: ECHO's answer, or a sum's high half
CYCLES = (0x101D16, 0x101D18)  # 32 bits, low half first: a command's address or answer
SUM = 0x101D1A  # 16 bits: a command's value or answer, low half

# ECHO answers the argument + 1 and the pass count; INFO one of INFO_ITEMS, by its argument: a special register by its number
# (VR, UPR, CPUCFGR, DCCFGR, ICCFGR, SR, TTMR, TTCR), or CLOCK for the firmware's clock global. The firmware reads ESR0 (0x40)
# and EEAR0 (0x30) by these numbers in its exception handler (0x29A).
ECHO, INFO = 1, 4
CLOCK = 0xFFFF
INFO_ITEMS = (0x0000, 0x0001, 0x0002, 0x0005, 0x0006, spr.SR, spr.TIMER_MODE, spr.TICK_COUNT, CLOCK)
# PEEK reads any aligned word; POKE writes one, only inside POKE_RANGE. The computer puts the address in CYCLES' two halves and
# a value in SUM (low) and REPLY (high); the answer echoes the address in CYCLES and the word in SUM/REPLY.
PEEK, POKE = 13, 14
POKE_RANGE = (ram.WORK.at, ram.CONTROL.end)
# SCWRITE n writes one byte of scaler sub-bank n (mt9700.scaler): offset in CYCLES' low byte, value in SUM's low byte;
# interrupts off, select byte put back. The answer's SUM is the old value, so the computer can restore it.
SCWRITE = 21
# PEEK2 answers two words: the one at the address in SUM/REPLY, the next in CYCLES. With argument 0 the address comes from
# CYCLES; with 1 it continues where the last PEEK2 stopped, so the computer reads RAM out 8 bytes a request with one field write.
PEEK2 = 23
# EXEC runs one of the program's requests, by its argument (hp_m27f.far.REQUESTS).
EXEC = 30
# The far tick: while the word at FAR_TICK holds TICK_MAGIC | n, the stub calls the program with FAR_TICK_REQUEST every 2**n
# passes, before it serves the mailbox. Any other value is off, so nothing runs after the power has been cut: RAM does not keep
# the word through that. It does keep it through a soft power cycle by the power button: the far tick and the running world
# survive one, and the world came back by itself (measured on the monitor).
FAR_TICK = ram.CONTROL.at + 0xF0
TICK_MAGIC = 0x71C40000
FAR_TICK_REQUEST = 0


# ---- the computer's side

SPAN = 0x0C  # 0x101D10-0x101D1B
# Every request ends by waiting for the stub to clear the command, then reading the
# answer: a main-loop pass can outlast serdb's ~33 ms per step, and a request written
# before the last one is answered would have its fields overwritten by that answer.
DONE = (Wait(MAILBOX), Read(MAILBOX, SPAN))
ARGUMENT_MAX = 0x7F  # the argument byte (0x101D11) keeps bits 0-6 only


def word(reg_lo: int, reg_hi: int, value: int) -> list[Write]:
    """A 32-bit value into two 16-bit mailbox fields, as bytes."""
    return [
        Write(reg + i, (half >> 8 * i) & 0xFF)
        for reg, half in ((reg_lo, value & 0xFFFF), (reg_hi, value >> 16))
        for i in (0, 1)
    ]


def peek(addr: int) -> list[Step]:
    """Read the aligned word at `addr` (the answer: cycles = addr, sum = word)."""
    return [
        *word(*CYCLES, addr),
        Write(MAILBOX, PEEK),
        *DONE,
    ]


def poke(addr: int, value: int) -> list[Step]:
    """Write `value` at `addr`, which the stub accepts only inside POKE_RANGE."""
    return [
        *word(*CYCLES, addr),
        *word(SUM, REPLY, value),
        Write(MAILBOX, POKE),
        *DONE,
    ]


def request(command: int, argument: int) -> list[Step]:
    """Any command of the stub's, with its argument byte."""
    if not (0 < command < 0x100 and 0 <= argument <= ARGUMENT_MAX):
        raise ValueError(f"command 1-255, argument 0-{ARGUMENT_MAX}")
    return [Write(MAILBOX + 1, argument), Write(MAILBOX, command), *DONE]


def far(number: int, cycles: int = 0) -> list[Step]:
    """Run far request `number` (hp_m27f.far.REQUESTS) through EXEC, with `cycles` in CYCLES
    for it to read; the answer's cycles and sum are the request's two words."""
    return [*word(*CYCLES, cycles), *request(EXEC, number)]


def tick(every_log2: int | None) -> list[Step]:
    """Start the far image's tick every 2**n passes, or stop it (None)."""
    if every_log2 is not None and not 0 <= every_log2 < 32:
        raise ValueError("n is 0-31")
    return poke(FAR_TICK, 0 if every_log2 is None else TICK_MAGIC | every_log2)


@dataclass(frozen=True)
class Answer:
    done: bool  # the stub cleared the command
    cycles: int
    sum: int
    reply: int  # the sum's high half, or ECHO's answer


class ReadFailed(ValueError):
    """serdb could not read an answer back."""


def answers(serdb_output: str) -> list[Answer]:
    """Every read of the mailbox in `serdb run`'s output, in order. serdb prints "failed" in place of the bytes of a read that
    did."""
    at = f"0x{MAILBOX:06X}:"
    return [_decode(line[len(at) :]) for line in serdb_output.splitlines() if line.startswith(at)]


def _decode(line: str) -> Answer:
    if not re.fullmatch(rf"( [0-9a-fA-F]{{2}}){{{SPAN}}}", line.rstrip()):
        raise ReadFailed(
            f'serdb did not read the answer\'s {SPAN} bytes: it printed "{line.strip()}"'
        )
    b = bytes.fromhex(line)

    def u16(reg: int) -> int:
        off = reg - MAILBOX
        return b[off] | b[off + 1] << 8

    reply = u16(REPLY)
    return Answer(
        done=b[0] == 0,
        reply=reply,
        cycles=u16(CYCLES[0]) | u16(CYCLES[1]) << 16,
        sum=u16(SUM) | reply << 16,
    )
