"""AEON R2 assembler: assembly text to big-endian machine code.

It reads the syntax the disassembler prints, and every encoding fact comes from
the same `aeon.isa.ISA` the decoder uses. So the two cannot disagree about a
field; whether that shared table is *right* is checked separately, against the
vendor disassembler's vectors (tests/test_isa.py) and real firmware
(`aeon.targets`).

Branch targets are absolute addresses or labels. The encoded displacement is
`target - here` in bytes, measured from the branch instruction's own address.
Out-of-range operands raise `AsmError`; nothing is silently truncated.

Source syntax: one instruction per line, optional leading `label:`, and
comments after `#` or `;`.
"""

import re
from collections.abc import Mapping

from .encoding import AsmError
from .isa import ISA

_LABEL = re.compile(r"\s*([A-Za-z_.][\w.]*)\s*:")


def encode(
    mnemonic: str, operands: str = "", here: int = 0, labels: Mapping[str, int] | None = None
) -> bytes:
    """Encode one instruction at address `here` to big-endian bytes."""
    form = ISA.form(mnemonic)
    word = form.encode(form.parse(operands, labels or {}), here)
    return word.to_bytes(form.width, "big")


def _statement(line: str) -> tuple[list[str], str]:
    """(labels, instruction text) of one source line, comments removed."""
    for marker in ("#", ";"):
        line = line.split(marker, 1)[0]
    labels = []
    while m := _LABEL.match(line):
        labels.append(m.group(1))
        line = line[m.end() :]
    return labels, line.strip()


def assemble(source: str, base: int = 0) -> bytes:
    """Assemble multi-line source; the first instruction is at `base`."""
    items: list[tuple[int, str, str, int]] = []  # (addr, mnemonic, operands, line number)
    labels: dict[str, int] = {}
    addr = base
    for lineno, raw in enumerate(source.splitlines(), 1):
        names, text = _statement(raw)
        for name in names:
            if name in labels:
                raise AsmError(f"line {lineno}: label {name!r} defined twice")
            labels[name] = addr
        if not text:
            continue
        mnemonic, _, operands = text.partition(" ")
        items.append((addr, mnemonic, operands, lineno))
        addr += ISA.form(mnemonic).width
    out = bytearray()
    for here, mnemonic, operands, lineno in items:
        try:
            out += encode(mnemonic, operands, here, labels)
        except AsmError as e:
            raise AsmError(f"line {lineno}: {e}") from e
    return bytes(out)


def split(addr: int) -> tuple[int, int]:
    """(hi, lo) with `(hi << 16) + lo == addr` and lo a signed 16-bit offset, the pair a `movhi` and a load or store
    offset build."""
    lo = ((addr & 0xFFFF) ^ 0x8000) - 0x8000
    return ((addr - lo) >> 16) & 0xFFFF, lo


__all__ = ["AsmError", "assemble", "encode", "split"]
