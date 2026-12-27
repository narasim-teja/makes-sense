"""Loads and stores, with addresses and stored values where the code makes them known.

An access's address is known when its base register holds a known number
(`aeon.values`). Accesses relative to the stack frame report the frame
offset instead. A store's value is known when its data register holds a
known number.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .decoder import Instruction
from .semantics import MASK, MEMORY, Frame, Kind
from .values import Regs, constant, propagate


@dataclass(frozen=True)
class Access:
    ins: Instruction
    kind: Kind
    address: int | None  # absolute address, if known
    frame_offset: int | None  # offset in the current stack frame, if frame-relative
    value: int | None  # stores only: the value written, if known

    @property
    def store(self) -> bool:
        return self.kind.store


def access(ins: Instruction, regs: Regs) -> Access | None:
    """The load or store `ins` makes with registers `regs`, or None."""
    kind = MEMORY.get(ins.mnemonic)
    if kind is None:
        return None
    v = ins.values
    base = regs.get(v["A"])
    frame = base.offset + v["o"] if isinstance(base, Frame) else None
    number = constant(regs, v["A"])
    addr = None if number is None else (number + v["o"]) & MASK
    value = None
    if kind.store and (data := constant(regs, v["B"])) is not None:
        value = data & ((1 << 8 * kind.width) - 1)
    return Access(ins, kind, addr, frame, value)


def accesses(listing: Iterable[Instruction]) -> Iterator[Access]:
    """Every load and store, in listing order."""
    for ins, regs in propagate(listing):
        if (a := access(ins, regs)) is not None:
            yield a
