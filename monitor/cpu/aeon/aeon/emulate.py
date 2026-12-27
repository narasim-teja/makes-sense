"""Run AEON R2 code on concrete values, to test code we write before it runs
on a chip.

What each instruction does comes only from `aeon.semantics` (register
results, loads and stores, compares, branches) and the decoder's control
flow, the same tables the analyses use; nothing here describes an
instruction a second time. An instruction those tables give no meaning
raises `Unsupported`, so a test never passes over code the emulator does not
understand. The exceptions are the machine's own state: `bg.mfspr` and `bg.mtspr`
go to the caller's `spr` and `spr_write`, and cache maintenance, which
changes nothing a program can see, is only recorded in `cache_ops`. Memory is
the caller's: `load` and `store` see every access, so a test can model the
flash, the registers and the RAM it needs and record what the code did.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from .abi import LINK
from .decoder import decode
from .encoding import Flow
from .semantics import (
    BRANCH_IF,
    BRANCH_ON_FLAG,
    CACHE_MAINTENANCE,
    EVALUATE,
    MASK,
    MEMORY,
    SELECT,
    SET_FLAG,
    Const,
    decide,
    select,
)


class Unsupported(Exception):
    """An instruction with no meaning in the semantics tables."""


@dataclass
class Machine:
    fetch: Callable[[int], bytes]  # at least 4 bytes of code at an address
    load: Callable[[int, int], int]  # (address, width) -> value
    store: Callable[[int, int, int], None]  # (address, width, value)
    spr: Callable[[int], int] = lambda n: 0  # special register reads (mfspr), by number
    spr_write: Callable[[int, int], None] = lambda n, x: None  # mtspr
    regs: list[int] = field(default_factory=lambda: [0] * 32)
    flag: bool = False
    steps: int = 0
    cache_ops: list = field(default_factory=list)  # (mnemonic, address, way) in order

    def _get(self, r: int) -> Const:
        return Const(self.regs[r] & MASK, False)

    def step(self, pc: int) -> int:
        """Execute the instruction at `pc`; return the next pc."""
        ins = decode(self.fetch(pc), 0, base=pc)
        m, v, after = ins.mnemonic, ins.values, pc + ins.length
        self.steps += 1
        if m in EVALUATE:
            result = EVALUATE[m](v, self._get)
            if not isinstance(result, Const):
                raise Unsupported(f"{ins}: no value")
            self.regs[v["D"]] = result.value & MASK
            return after
        if m in MEMORY:
            kind = MEMORY[m]
            addr = (self.regs[v["A"]] + v["o"]) & MASK
            if kind.store:
                self.store(addr, kind.width, self.regs[v["B"]] & ((1 << 8 * kind.width) - 1))
            else:
                x = self.load(addr, kind.width)
                if kind.signed and x >> (8 * kind.width - 1):
                    x -= 1 << 8 * kind.width
                self.regs[v["D"]] = x & MASK
            return after
        if m == "bg.mfspr":  # rD = SPR[rA | u]: the machine's, not a value the tables know
            self.regs[v["D"]] = self.spr(self.regs[v["A"]] | v["u"]) & MASK
            return after
        if m == "bg.mtspr":  # SPR[rA | u] = rB
            self.spr_write(self.regs[v["A"]] | v["u"], self.regs[v["B"]] & MASK)
            return after
        if m in CACHE_MAINTENANCE:
            self.cache_ops.append((m, (self.regs[v["A"]] + v.get("o", 0)) & MASK, v.get("u")))
            return after
        if m in SET_FLAG:
            self.flag = bool(decide(SET_FLAG[m], v, self._get))
            return after
        if m in SELECT:  # rD = flag ? first : second
            self.regs[v["D"]] = select(m, v, self._get, self.flag).value & MASK
            return after
        if m in BRANCH_IF:
            return ins.targets[0] if decide(BRANCH_IF[m], v, self._get) else after
        if m in BRANCH_ON_FLAG:
            return ins.targets[0] if self.flag == BRANCH_ON_FLAG[m] else after
        if ins.flow is Flow.JUMP:
            return ins.targets[0]
        if ins.flow is Flow.CALL:
            self.regs[LINK] = after
            return ins.targets[0]
        if ins.flow in (Flow.JUMP_REG, Flow.CALL_REG):
            target = self.regs[v["A"]] & MASK
            if ins.flow is Flow.CALL_REG:
                self.regs[LINK] = after
            return target
        if ins.flow is Flow.NONE and m.endswith(".nop"):
            return after
        raise Unsupported(str(ins))

    def run(self, pc: int, until: Callable[[int], bool], limit: int = 1_000_000) -> int:
        """Step from `pc` until `until(pc)` holds; return that pc. Raises
        RuntimeError past `limit` steps (a loop that never ends)."""
        while not until(pc):
            if self.steps >= limit:
                raise RuntimeError(f"no stop after {limit} steps (pc 0x{pc:X})")
            pc = self.step(pc)
        return pc
