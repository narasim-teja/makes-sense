"""Decode AEON R2 machine code into instructions.

`decode` reads one instruction at an offset; `decode_region` walks a byte
range. The meaning of the bits comes only from `aeon.isa.ISA`. A word no form
matches becomes an `unknown` instruction carrying its raw bytes and width, so a
listing stays aligned to the real instruction stream and never invents code.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from .encoding import Flow, Form
from .isa import ISA


@dataclass(frozen=True)
class Instruction:
    addr: int
    raw: bytes
    form: Form | None  # None: no form matches (unknown)
    values: Mapping[str, int] = field(default_factory=dict)  # operand values by field letter

    @property
    def length(self) -> int:
        return len(self.raw)

    @property
    def known(self) -> bool:
        return self.form is not None

    @property
    def mnemonic(self) -> str:
        return self.form.mnemonic if self.form else "unknown"

    @property
    def operands(self) -> str:
        if self.form is None:
            return f"opcode=0x{self.raw[0] >> 2:02x}"
        return self.form.format(self.values)

    @property
    def flow(self) -> Flow | None:
        """Control-flow class; None when unknown (it could be anything)."""
        return self.form.flow if self.form else None

    @property
    def targets(self) -> tuple[int, ...]:
        return self.form.targets(self.values) if self.form else ()

    @property
    def written(self) -> tuple[int, ...]:
        return self.form.written(self.values) if self.form else ()

    @property
    def text(self) -> str:
        """Assembly text, in the syntax `aeon.assembler` reads back."""
        return f"{self.mnemonic} {self.operands}".rstrip()

    def __str__(self) -> str:
        hexb = " ".join(f"{b:02x}" for b in self.raw)
        return f"0x{self.addr:06X}:  {hexb:<12}  {self.text}"


def decode(data: bytes, offset: int, base: int = 0) -> Instruction:
    """Decode one instruction at data `offset`. Its address is `base + offset`
    (`base` is the load address of `data[0]`). Raises IndexError past the end."""
    width = ISA.width_of(data[offset])
    raw = bytes(data[offset : offset + width])
    if len(raw) < width:
        raise IndexError(f"instruction at 0x{offset:X} runs past end of data")
    addr = base + offset
    hit = ISA.match(int.from_bytes(raw, "big"), width, addr)
    if hit is None:
        return Instruction(addr, raw, None)
    return Instruction(addr, raw, hit[0], hit[1])


def decode_region(
    data: bytes,
    start: int,
    *,
    base: int = 0,
    count: int | None = None,
    nbytes: int | None = None,
) -> Iterator[Instruction]:
    """Yield instructions from data offset `start`, limited by `count` or
    `nbytes`. Addresses are `base + offset`."""
    pc = start
    end = min(len(data), start + nbytes if nbytes is not None else len(data))
    n = 0
    while pc < end and (count is None or n < count):
        ins = decode(data, pc, base)
        yield ins
        pc += ins.length
        n += 1
