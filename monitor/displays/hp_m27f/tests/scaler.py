"""The chip around the far image, for emulator tests: the select byte and the sub-banks behind it, the tick timer and the firmware's
ms count kept by its interrupt, the stub's pass counter, and the image's header in flash."""

from aeon import harness, spr
from mt9700 import riu, scaler

from hp_m27f import firmware, mailbox, ram, stub

RAM = range(ram.SCRATCH, 0xB000C000)
STACK = 0xB000BFFC
STEP = 700  # tick-timer cycles a read of the timer moves time on


class Scaler:
    """Time moves STEP cycles a read of the tick timer. Each wrap of the timer is the firmware's ms interrupt: with interrupts on it
    adds one to the ms count; with them off it is pending (one at most), delivered when they come back on, and any further wrap
    while one is pending is lost."""

    def __init__(self, image, garbage=3):
        self.header = image.image[: stub.FAR_HEADER]
        self.select = 0x11
        self.banks = {(s, o): (s * 7 + o) & 0xFF for s in range(48) for o in range(1, 0x100)}
        self.sr = spr.SR_INTERRUPTS | 1
        self.t, self.ms, self.pending = 0, 5_000, False
        self.counter = 0
        self.m = harness.Memory(image.program, RAM, io=self.io, garbage=garbage)

    def io(self, a, w, v):
        if a == riu.bus_address(scaler.SCALER_SELECT):
            if v is None:
                return self.select
            self.select = v
            return None
        if a == firmware.MS_COUNTER:
            return self.ms if v is None else None
        if a == riu.bus_address(mailbox.COUNTER):
            if v is None:
                return self.counter
            self.counter = v & 0xFFFF
            return None
        for off in range(1, 0x100):
            if a == riu.bus_address(scaler.SCALER_SELECT + off):
                if v is None:
                    return self.banks.get((self.select, off), 0)
                self.banks[self.select, off] = v
                return None
        if v is not None:
            return None
        off = a - stub.FAR_AT
        return (
            int.from_bytes(self.header[off : off + w], "little")
            if 0 <= off < len(self.header)
            else 0
        )

    def interrupt(self):
        if self.sr & spr.SR_INTERRUPTS:
            self.ms += 1
        else:
            self.pending = True

    def spr(self, n):
        if n == spr.SR:
            return self.sr
        if n == spr.TICK_COUNT:
            self.t += STEP
            if self.t >= firmware.TICK_PERIOD:
                self.t -= firmware.TICK_PERIOD
                self.interrupt()
            return self.t
        if n == spr.TIMER_MODE:
            return firmware.TICK_PERIOD
        return 0

    def spr_write(self, n, x):
        if n == spr.SR:
            self.sr = x
            if x & spr.SR_INTERRUPTS and self.pending:
                self.pending = False
                self.ms += 1

    def call(self, name, *args):
        return harness.call(
            self.m,
            name,
            *args,
            stack=STACK,
            spr=self.spr,
            spr_write=self.spr_write,
            limit=200_000_000,
        )

    def word(self, addr):
        return int.from_bytes(self.m.read(addr, 4), "little")
