"""The stub: our 4 KB of code beside the firmware's, in assembly. The firmware's main loop, its key poll and its font writes pass
through it (hp_m27f.firmware has the calls, hp_m27f.patch changes them).

- **The mailbox** (`mailbox_source`) runs on every pass of the main loop: it counts the pass, calls the far image's tick
  (hp_m27f.far) when that is on, and serves one request of the computer's.
- **KEYS and FONTS** (`Hook`) do what the firmware's call did and keep a word for the program.

The stub is kept byte for byte as it has run on the monitor (tests/test_patch.py). So it still has the research commands, which the
worlds do not use: they and what they need are in hp_m27f.research.
"""

from collections.abc import Callable
from dataclasses import dataclass

from aeon import assemble, spr
from aeon.assembler import split
from mt9700 import riu
from mt9700.scaler import SCALER_SELECT

from . import ram, research
from .firmware import (
    CLOCK_GLOBAL,
    FONT_HOOKS,
    FONT_SELECT,
    KEY_BUTTONS,
    KEY_HOOKS,
    KEY_POLL,
    TARGET,
)
from .mailbox import (
    CLOCK,
    COUNTER,
    CYCLES,
    ECHO,
    EXEC,
    FAR_TICK,
    FAR_TICK_REQUEST,
    INFO,
    INFO_ITEMS,
    MAILBOX,
    PEEK,
    PEEK2,
    POKE,
    POKE_RANGE,
    REPLY,
    SCWRITE,
    SUM,
    TICK_MAGIC,
)
from .ram import SCRATCH

STUB = 0x3000  # our code: the zero fill before the main code (file 0x9000)
# KEYS keeps the key poll's byte at KEYS_AT + 4 for the program and, while KEYS_AT holds KEYS_MAGIC (world mode), answers the four
# buttons as released, so the firmware's menus do not open over the world.
KEYS_ROUTINE = STUB + 0xF80  # the stub sector's last 128 bytes
KEYS_AT = ram.KEYS.at
KEYS_MAGIC = 0x6B657973  # "keys"
# FONTS adds one to the word at FONTS_AT and goes on to FONT_SELECT, so the program learns of every write the firmware makes to
# glyphs it holds, and draws again.
FONTS_ROUTINE = STUB + 0xF40  # the 64 bytes before the keys routine
FONTS_AT = ram.FONTS.at
# EXEC and the far tick call the far image (FAR_AT, in the free flash past the firmware's image) with the request in r25, and
# answer its two result words (cycles = r30, sum and reply = r31). The far image starts with FAR_HEADER: FAR_MAGIC, then its
# entry's address; without the magic (an erased sector) nothing is called and the command is only cleared. The entry
# (hp_m27f.far) keeps r1-r9 and r11-r22 and returns to r9.
FAR_AT = 0x9D000  # file 0xA3000, the first sector past the firmware image (image.image_end)
FAR_MAGIC = int.from_bytes(b"SENS", "little")  # the image's first word, as the CPU loads it
FAR_HEADER = 16  # magic, entry, length of the image, its CRC-32 (the computer checks the last two)
# Offsets in SCRATCH: the stub's r9, which command called, and r10, the C translation's scratch register (aeon.openrisc.SCRATCH),
# which the firmware wants kept and the far image's entry does not keep; then the address the next PEEK2 1 reads.
FAR_LINK, FAR_SITE, FAR_R10 = 0, 4, 8
PEEK2_NEXT = 60
SR, SR_INTERRUPTS = spr.SR, spr.SR_INTERRUPTS


def mailbox_source(info_at: int) -> str:
    """The on-chip stub. Each pass it counts in COUNTER, calls the far image's tick when that is on, then serves the mailbox (each
    command is described where hp_m27f.mailbox and hp_m27f.research number it). A time is a raw difference of the tick timer's
    count; the computer corrects a run the timer restarted in, once INFO gives the period. Then it tail-calls TARGET. It uses
    only r2, r23..r31 and r9 (saved in SCRATCH around a call), which the caller does not keep across a call (`aeon.abi`), so it
    needs no stack."""
    hi, lo = split(riu.bus_address(COUNTER))
    mhi, cmd = split(riu.bus_address(MAILBOX))
    arg = split(riu.bus_address(MAILBOX + 1))[1]
    reply = split(riu.bus_address(REPLY))[1]
    cyc_lo, cyc_hi = (split(riu.bus_address(r))[1] for r in CYCLES)
    sum_lo = split(riu.bus_address(SUM))[1]
    scr = SCRATCH & 0xFFFF
    sel = split(riu.bus_address(SCALER_SELECT))[1]
    if split(riu.bus_address(SCALER_SELECT))[0] != mhi:
        raise ValueError("the scaler bank must share the mailbox's bus high half")
    if {split(riu.bus_address(r))[0] for r in (MAILBOX, REPLY, *CYCLES, SUM, COUNTER)} != {mhi}:
        raise ValueError("the mailbox and the counter must share one bus high half")
    return f"""
        bg.movhi r23, {hi:#x}
        bg.lhz r24, {lo}(r23)
        bt.addi r24, 1
        bg.sh {lo}(r23), r24
    mail:
        bg.movhi r23, {mhi:#x}
{research.auto_source(lo)}    far_tick:
        bg.movhi r25, {split(FAR_TICK)[0]:#x}
        bg.lwz r25, {split(FAR_TICK)[1]}(r25)
        bn.srli r26, r25, 16
        bg.ori r27, r0, {TICK_MAGIC >> 16:#x}
        bg.bne r26, r27, mail_cmd
        bg.andi r26, r25, 31
        bt.movi r27, 1
        bn.sll r27, r27, r26
        bt.addi r27, -1
        bg.lhz r26, {lo}(r23)
        bn.and r26, r26, r27
        bg.bnei r26, 0, mail_cmd
        bt.movi r25, {FAR_TICK_REQUEST}
        bt.movi r24, 0
        bg.j far_call
    mail_cmd:
        bg.lbz r24, {cmd}(r23)
        bg.beqi r24, 0, done
        bg.lbz r25, {arg}(r23)
        bg.beqi r24, {ECHO}, echo
        bg.beqi r24, {INFO}, info
        bg.beqi r24, {PEEK}, peek
        bg.beqi r24, {POKE}, poke
        bg.ori r26, r0, {SCWRITE}
        bg.beq r24, r26, scwrite
        bg.ori r26, r0, {PEEK2}
        bg.beq r24, r26, peek2
        bg.ori r26, r0, {research.GRID}
        bg.beq r24, r26, grid
        bg.ori r26, r0, {research.EVENTS}
        bg.beq r24, r26, grid
        bg.ori r26, r0, {research.PROFILE}
        bg.beq r24, r26, profile
        bg.ori r26, r0, {research.COMPACT}
        bg.beq r24, r26, compact
        bg.ori r26, r0, {EXEC}
        bg.beq r24, r26, exec
        bg.j finish
{research.grid_source(mhi)}    peek2:
        bg.movhi r2, {SCRATCH >> 16:#x}
        bg.lwz r30, {scr + PEEK2_NEXT}(r2)
        bg.bnei r25, 0, peek2_go
        bg.lhz r26, {cyc_lo}(r23)
        bg.lhz r27, {cyc_hi}(r23)
        bn.slli r27, r27, 16
        bn.or r30, r26, r27
    peek2_go:
        bg.andi r26, r30, 3
        bg.bnei r26, 0, finish
        bg.lwz r31, 0(r30)
        bg.lwz r24, 4(r30)
        bg.addi r26, r30, 8
        bg.sw {scr + PEEK2_NEXT}(r2), r26
        bt.mov r30, r24
        bg.j results
    scwrite:
        bg.lbz r26, {cyc_lo}(r23)
        bn.slli r26, r26, 1
        bn.add r26, r26, r23
        bg.lbz r27, {cyc_lo}(r23)
        bg.andi r27, r27, 1
        bn.sub r26, r26, r27
        bg.lbz r27, {sum_lo}(r23)
        bg.ori r28, r0, {SR:#x}
        bg.mfspr r29, r28, 0x0
        bg.ori r30, r0, {0xFFFF & ~SR_INTERRUPTS:#x}
        bn.and r30, r29, r30
        bg.mtspr r28, r30, 0x0
        bg.lbz r24, {sel}(r23)
        bg.sb {sel}(r23), r25
        bg.lbz r31, {sel}(r26)
        bg.sb {sel}(r26), r27
        bg.sb {sel}(r23), r24
        bg.mtspr r28, r29, 0x0
        bg.movhi r30, 0
        bg.j results
    peek:
        bg.lhz r26, {cyc_lo}(r23)
        bg.lhz r27, {cyc_hi}(r23)
        bn.slli r27, r27, 16
        bn.or r30, r26, r27
        bg.andi r26, r30, 3
        bg.bnei r26, 0, finish
        bg.lwz r31, 0(r30)
        bg.j results
    poke:
        bg.lhz r26, {cyc_lo}(r23)
        bg.lhz r27, {cyc_hi}(r23)
        bn.slli r27, r27, 16
        bn.or r30, r26, r27
        bg.andi r26, r30, 3
        bg.bnei r26, 0, finish
        bn.srli r27, r30, 16
        bg.ori r26, r0, {POKE_RANGE[0] >> 16:#x}
        bg.bne r27, r26, finish
        bg.andi r27, r30, 0xFFFF
        bg.ori r26, r0, {POKE_RANGE[0] & 0xFFFF:#x}
        bg.bgtu r26, r27, finish
        bg.ori r26, r0, {POKE_RANGE[1] & 0xFFFF:#x}
        bg.bleu r26, r27, finish
        bg.lhz r26, {sum_lo}(r23)
        bg.lhz r27, {reply}(r23)
        bn.slli r27, r27, 16
        bn.or r27, r27, r26
        bg.sw 0(r30), r27
        bg.lwz r31, 0(r30)
        bg.j results
    info:
        bg.ori r26, r0, {len(INFO_ITEMS)}
        bg.bleu r26, r25, finish
        bn.slli r26, r25, 1
        bg.movhi r27, {info_at >> 16:#x}
        bg.ori r27, r27, {info_at & 0xFFFF:#x}
        bn.add r27, r27, r26
        bg.lhz r26, 0(r27)
        bg.ori r27, r0, {CLOCK:#x}
        bg.beq r26, r27, clock
        bg.mfspr r30, r26, 0x0
        bg.j report
    clock:
        bg.movhi r27, {CLOCK_GLOBAL >> 16:#x}
        bg.lwz r30, {CLOCK_GLOBAL & 0xFFFF}(r27)
    report:
        bg.sh {cyc_lo}(r23), r30
        bn.srli r30, r30, 16
        bg.sh {cyc_hi}(r23), r30
        bg.j finish
    echo:
        bt.addi r25, 1
        bg.sh {reply}(r23), r25
        bg.lhz r26, {lo}(r23)
        bg.sh {cyc_lo}(r23), r26
        bg.j finish
{research.profile_source(mhi)}    exec:
        bt.movi r24, 1
    far_call:
        bg.movhi r27, {FAR_AT >> 16:#x}
        bg.ori r27, r27, {FAR_AT & 0xFFFF:#x}
        bg.lwz r26, 0(r27)
        bg.movhi r28, {FAR_MAGIC >> 16:#x}
        bg.ori r28, r28, {FAR_MAGIC & 0xFFFF:#x}
        bg.bne r26, r28, far_back
        bg.movhi r2, {SCRATCH >> 16:#x}
        bg.sw {scr + FAR_LINK}(r2), r9
        bg.sw {scr + FAR_SITE}(r2), r24
        bg.sw {scr + FAR_R10}(r2), r10
        bg.lwz r27, 4(r27)
        bt.jalr r27
        bg.movhi r2, {SCRATCH >> 16:#x}
        bg.lwz r10, {scr + FAR_R10}(r2)
        bg.lwz r9, {scr + FAR_LINK}(r2)
        bg.lwz r24, {scr + FAR_SITE}(r2)
        bg.movhi r23, {mhi:#x}
        bg.bnei r24, 0, results
        bg.j mail_cmd
    far_back:
        bg.bnei r24, 0, finish
        bg.j mail_cmd
{research.compact_source()}{research.profile_start_source()}    results:
        bg.sh {cyc_lo}(r23), r30
        bn.srli r30, r30, 16
        bg.sh {cyc_hi}(r23), r30
        bg.sh {sum_lo}(r23), r31
        bn.srli r31, r31, 16
        bg.sh {reply}(r23), r31
    finish:
        bg.sb {cmd}(r23), r0
    done:
        bg.j {TARGET:#x}
    """


def keys_source() -> str:
    """The keys routine, called where the firmware called its key poll; it needs only r5-r7, which a callee may use
    (the poll itself uses them), and the stack for its link. The buttons answer released only while the far tick runs
    too: a magic word left in RAM by an image that no longer ticks (RAM survives a soft power cycle, by the power button)
    cannot keep the firmware from its own buttons."""
    hi, lo = split(KEYS_AT)
    return f"""
        bt.addi r1, -8
        bn.sw 4(r1), r9
        bg.jal {KEY_POLL:#x}
        bn.lwz r9, 4(r1)
        bt.addi r1, 8
        bg.movhi r5, {hi:#x}
        bg.sb {lo + 4}(r5), r3
        bg.lwz r6, {lo}(r5)
        bg.movhi r7, {KEYS_MAGIC >> 16:#x}
        bg.ori r7, r7, {KEYS_MAGIC & 0xFFFF:#x}
        bg.bne r6, r7, keys_out
        bg.movhi r6, {split(FAR_TICK)[0]:#x}
        bg.lwz r6, {split(FAR_TICK)[1]}(r6)
        bn.srli r6, r6, 16
        bg.ori r7, r0, {TICK_MAGIC >> 16:#x}
        bg.bne r6, r7, keys_out
        bg.ori r3, r3, {KEY_BUTTONS:#x}
    keys_out:
        bt.jr r9
    """


def fonts_source() -> str:
    """The fonts routine, called where the firmware selected its font port: one more font write at FONTS_AT, then on
    to FONT_SELECT with the call's arguments (r3-r5) and return address (r9) as they were. It uses r6 and r7, which
    the callers do not keep across a call."""
    hi, lo = split(FONTS_AT)
    return f"""
        bg.movhi r6, {hi:#x}
        bg.lwz r7, {lo}(r6)
        bt.addi r7, 1
        bg.sw {lo}(r6), r7
        bg.j {FONT_SELECT:#x}
    """


@dataclass(frozen=True)
class Hook:
    """Firmware calls retargeted to a routine of ours in the stub's sector, after the mailbox stub."""

    name: str
    sites: dict[int, bytes]  # each call's address -> the call the dump holds there
    at: int  # the routine's address
    source: Callable[[], str]  # its assembly

    def routine(self) -> bytes:
        return assemble(self.source(), base=self.at)


KEYS = Hook("keys", KEY_HOOKS, KEYS_ROUTINE, keys_source)
FONTS = Hook("fonts", FONT_HOOKS, FONTS_ROUTINE, fonts_source)
ROUTINES = (FONTS, KEYS)  # in the order of their addresses


def mailbox_stub() -> bytes:
    """The stub's sector: the stub (`mailbox_source`) assembled at STUB, then INFO_ITEMS (halfwords), then each hook's routine at
    its address."""
    code_len = len(assemble(mailbox_source(STUB), base=STUB))  # the table moves no code
    info_at = (STUB + code_len + 1) & -2
    code = assemble(mailbox_source(info_at), base=STUB)
    info = b"".join(n.to_bytes(2, "little") for n in INFO_ITEMS)
    out = code + bytes(info_at - STUB - len(code)) + info
    for h in ROUTINES:
        if len(out) > h.at - STUB:
            raise ValueError(
                f"the stub is {len(out)} bytes: the {h.name} routine at {h.at:#x} would overlap it"
            )
        out += bytes(h.at - STUB - len(out)) + h.routine()
    return out
