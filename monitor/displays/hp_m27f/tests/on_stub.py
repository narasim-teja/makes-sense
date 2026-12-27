"""The stub run on the emulator, once from the main loop's hook, for tests/test_stub.py and tests/test_research.py: the pass
counter, the scaler's banks, RAM, the clocks, and the mailbox's bytes as serdb prints them."""

from aeon import spr
from aeon.emulate import Machine
from mt9700 import riu, scaler

from hp_m27f import firmware, mailbox, ram, serdb, stub
from hp_m27f.image import LOAD_OFFSET

COUNTER_BUS = riu.bus_address(mailbox.COUNTER)
COMMAND_BUS = riu.bus_address(mailbox.MAILBOX)
RAM = range(ram.SCRATCH, 0xB000C000)  # free RAM and the firmware's stack
STACK_POINTER = 0xB000BE00  # inside the firmware's stack, as the main loop's r1 is
START = [0, STACK_POINTER, *(0x1000 + r for r in range(2, 32))]  # registers at the hook
SR_NOW = 0x8017  # SR as INFO read it on the chip
TTMR_NOW = 0x600543A8  # TTMR as INFO read it on the chip: restart, interrupt, period 345,000
PERIOD = 345_000
CLOCK_HZ = 60_000_000  # what the test puts in the firmware's clock global
RIU_READ = 40  # cycles a register read takes on the chip (measured)
FREE_FLASH = stub.FAR_AT  # an address past the firmware's image, and some bytes to find there
MARK = bytes(range(64, 80))
FREE_RAM = ram.WORK.at
SELECT_BUS = riu.bus_address(scaler.SCALER_SELECT)


def run_stub(
    flash: bytes,
    count: int,
    seed: dict[int, int],
    ticks=(0, 0),
    ram_seed=b"",
    ram_at=0,
    state=None,
    live=None,
    budget=200_000,
    cycles=False,
):
    """Run the stub once from the hook, with the pass counter at `count` and RIU
    bytes from `seed`, carrying RIU and RAM over from `state` (an earlier run's
    machine) if given. `live` maps a bus address to the values its 16-bit loads
    return in turn (a register that changes while it is read). With `cycles`, time runs
    as on the chip: 1 cycle an instruction and RIU_READ a register read, and the tick
    count reads that time (`ticks` is not used). Returns (machine, end pc, RIU loads
    and stores in order)."""
    live = {a: v if callable(v) else iter(v) for a, v in (live or {}).items()}
    now = [0]  # the last tick count read: the time a callable live register sees
    regs = {**(state.riu if state is not None else {}), **seed}
    regs[COUNTER_BUS], regs[COUNTER_BUS + 1] = count & 0xFF, count >> 8
    log, mem, tick = [], {}, iter(ticks)
    select_bus = riu.bus_address(scaler.SCALER_SELECT)
    scaler_bank = range(select_bus, select_bus + 0x200)

    def banked(a: int) -> int:
        """A scaler-bank bus address, keyed by the sub-bank selected now."""
        return (regs.get(select_bus, 0) << 32) | a

    mem.update(state.ram if state is not None else {})
    mem.update({firmware.CLOCK_GLOBAL + i: (CLOCK_HZ >> 8 * i) & 0xFF for i in range(4)})
    mem.setdefault(firmware.MS_COUNTER, 0)
    mem.update({ram_at + i: b for i, b in enumerate(ram_seed)})

    clock = [0]

    def fetch(a: int) -> bytes:
        clock[0] += 1
        off = a + LOAD_OFFSET
        return flash[off : off + 4]

    def load(a: int, w: int) -> int:
        if a == firmware.MS_COUNTER and a in live:  # the firmware's millisecond count, ticking
            return next(live[a])
        if (
            a in RAM
            or a in range(firmware.CLOCK_GLOBAL, firmware.CLOCK_GLOBAL + 4)
            or a in range(firmware.MS_COUNTER, firmware.MS_COUNTER + 4)
        ):  # RAM first: it lies above the RIU's base too
            return int.from_bytes(bytes(mem.get(a + i, 0) for i in range(w)), "little")
        if a >= riu.RIU_BASE:
            clock[0] += RIU_READ
            log.append(("load", a, w))
            if a in live:
                v = live[a]
                return v(clock[0] if cycles else now[0]) if callable(v) else next(v)
            if a in scaler_bank and a != select_bus:
                return int.from_bytes(bytes(regs.get(banked(a + i), 0) for i in range(w)), "little")
            return int.from_bytes(bytes(regs.get(a + i, 0) for i in range(w)), "little")
        off = a + LOAD_OFFSET  # flash: the table, the far image
        return int.from_bytes(flash[off : off + w], "little")

    def store(a: int, w: int, x: int) -> None:
        if a in RAM:
            log.append(("ram", a, w, x))
            mem.update({a + i: (x >> 8 * i) & 0xFF for i in range(w)})
            return
        assert a >= riu.RIU_BASE, f"store outside the RIU and free RAM at {a:#x}"
        log.append(("store", a, w, x))
        for i in range(w):
            key = banked(a + i) if a in scaler_bank and a != select_bus else a + i
            regs[key] = (x >> 8 * i) & 0xFF

    sr = [SR_NOW]
    sr_writes = []

    def special(n: int) -> int:
        if n == spr.TICK_COUNT:
            now[0] = clock[0] if cycles else next(tick)
            log.append(("tick", now[0]))
            return now[0]
        if n == spr.TIMER_MODE:
            return TTMR_NOW
        if n == spr.SR:
            return sr[0]
        return 0x5A000000 | n  # any other special register: a value that names it

    def spr_write(n: int, x: int) -> None:
        assert n == spr.SR, f"mtspr to {n:#x}"
        sr_writes.append(x)
        log.append(("sr", x))  # in the same timeline as the RIU traffic
        sr[0] = x

    m = Machine(fetch, load, store, special, spr_write)
    m.regs = list(START)  # r0 zero, r1 a stack pointer, the rest marked
    end = m.run(stub.STUB, until=lambda pc: pc == firmware.TARGET, limit=budget)
    m.riu, m.ram, m.sr_writes = regs, mem, sr_writes
    return m, end, log


def mail(command: int, argument: int) -> dict[int, int]:
    return {COMMAND_BUS: command, riu.bus_address(mailbox.MAILBOX + 1): argument}


def mailbox_bytes(m) -> str:
    """The 12 mailbox bytes as serdb prints a read of them."""
    b = [m.riu.get(riu.bus_address(mailbox.MAILBOX + i), 0) for i in range(mailbox.SPAN)]
    return f"0x{mailbox.MAILBOX:06X}: " + " ".join(f"{x:02x}" for x in b)


def last_answer(serdb_output: str) -> mailbox.Answer:
    return mailbox.answers(serdb_output)[-1]


def words(steps) -> dict[int, int]:
    """The RIU bytes a mailbox request writes, minus the command (seeded separately)."""
    return {riu.bus_address(s.reg): s.value for s in steps if isinstance(s, serdb.Write)}


def scaler_byte(sub: int, offset: int) -> int:
    """The model's key for byte `offset` of scaler sub-bank `sub`."""
    return (sub << 32) | riu.bus_address(scaler.SCALER_SELECT + offset)
