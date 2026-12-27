"""Run translated C (`aeon.openrisc.Linked`) in the emulator, on a memory that catches the
one thing translation cannot: a read at another width than the write it reads.

The AEON loads data little-endian and GCC's OpenRISC backend assumes big-endian
(`aeon.openrisc`), so a value written as a word and read back as a byte (punning in the
C, or GCC narrowing a load) reads the wrong byte on the chip. `Memory` tags each RAM
byte with the store that wrote it and raises `MixedWidth` when a load of another
address or width reads it. Constants in flash are tagged by their directive's width.
Functions that move bytes without regard to type (`BYTEWISE`: memset, memcpy) are exempt:
what they read is not checked, and what they write is untagged.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from .abi import ARGUMENTS, LINK, STACK_POINTER
from .emulate import Machine
from .openrisc import Linked
from .semantics import MASK

BYTEWISE = ("memset", "memcpy")
RETURN = 0xFFFFFFF0  # a return address no code has: the call ends when it is reached


class MixedWidth(Exception):
    """A load read bytes that a store of another address or width wrote."""


Io = Callable[[int, int, int | None], int | None]  # (address, width, value or None) -> value


@dataclass
class Memory:
    """Flash holding `program`, RAM in `ram` (zero at the start, as the bss is), and `io`
    for anything else: called (address, width, None) for a load and (address, width,
    value) for a store; it raises for addresses it does not model."""

    program: Linked
    ram: range
    io: Io | None = None
    garbage: int | None = None  # if set, RAM never written reads as noise from this seed (a chip's)
    bytes: dict[int, int] = field(default_factory=dict)
    tags: dict[int, tuple[int, int] | None] = field(default_factory=dict)
    pc: int = 0  # the instruction running, set by the caller before each step
    loads: list[tuple[int, int]] = field(default_factory=list)  # (address, width) of RAM loads

    def __post_init__(self):
        p = self.program
        self._bytewise = [
            range(p.symbols[name], p.ends[name]) for name in BYTEWISE if name in p.symbols
        ]
        self._flash = range(p.base, p.base + len(p.image))

    def _exempt(self) -> bool:
        return any(self.pc in r for r in self._bytewise)

    def load(self, a: int, w: int) -> int:
        if a in self._flash:
            tag = self.program.data_widths.get(a)
            off = a - self.program.base
            if not self._exempt() and a >= self.program.rodata and tag not in (None, w):
                raise MixedWidth(
                    f"pc {self.pc:#x}: {w}-byte load of a {tag}-byte constant at {a:#x}"
                )
            return int.from_bytes(self.program.image[off : off + w], "little")
        if a in self.ram:
            if not self._exempt():
                for i in range(w):
                    tag = self.tags.get(a + i)
                    if tag is not None and tag != (a, w):
                        raise MixedWidth(
                            f"pc {self.pc:#x}: {w}-byte load at {a:#x} reads a "
                            f"{tag[1]}-byte store at {tag[0]:#x}"
                        )
            self.loads.append((a, w))
            return int.from_bytes(bytes(self._byte(a + i) for i in range(w)), "little")
        if self.io is None:
            raise KeyError(f"pc {self.pc:#x}: load at {a:#x} outside flash and RAM")
        return self.io(a, w, None)

    def _byte(self, a: int) -> int:
        if a in self.bytes or self.garbage is None:
            return self.bytes.get(a, 0)
        return ((a * 2654435761 + self.garbage * 40503) >> 13) & 0xFF

    def store(self, a: int, w: int, x: int) -> None:
        if a in self.ram:
            tag = None if self._exempt() else (a, w)
            for i in range(w):
                self.bytes[a + i] = (x >> 8 * i) & 0xFF
                self.tags[a + i] = tag
            return
        if self.io is None:
            raise KeyError(f"pc {self.pc:#x}: store at {a:#x} outside RAM")
        self.io(a, w, x)

    def write(self, a: int, data: bytes, width: int = 1) -> None:
        """Put `data` in RAM as stores of `width` bytes would (a test's input)."""
        for k in range(0, len(data), width):
            for i in range(width):
                self.bytes[a + k + i] = data[k + i]
                self.tags[a + k + i] = (a + k, width)

    def read(self, a: int, n: int) -> bytes:
        return bytes(self._byte(a + i) for i in range(n))


def call(
    memory: Memory,
    name: str,
    *args: int,
    stack: int,
    spr: Callable[[int], int] = lambda n: 0,
    spr_write: Callable[[int, int], None] = lambda n, x: None,
    limit: int = 5_000_000,
) -> tuple[int, Machine]:
    """Call the program's function `name` with `args` in r3.. and the stack pointer at
    `stack`; return r11 (OpenRISC's result register) and the machine."""
    p = memory.program

    def fetch(a: int) -> bytes:
        memory.pc = a
        off = a - p.base
        return p.image[off : off + 4]

    m = Machine(fetch, memory.load, memory.store, spr, spr_write)
    m.regs[STACK_POINTER] = stack
    m.regs[LINK] = RETURN
    if len(args) > len(ARGUMENTS):
        raise ValueError(f"{len(args)} arguments; only {len(ARGUMENTS)} go in registers")
    for k, x in enumerate(args):
        m.regs[ARGUMENTS[k]] = x & MASK
    m.run(p.symbols[name], until=lambda pc: pc == RETURN, limit=limit)
    return m.regs[11], m
