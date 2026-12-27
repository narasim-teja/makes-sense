"""Register addressing on the MT9700's RIU (MStar's register bus).

Firmware names registers by number, MStar style: `0x101C68` is bank 0x101C,
byte 0x68. Read from the HP M27f firmware's register accessors:

- Register N is at bus address `RIU_BASE + 2*N - (N & 1)`, so each 16-bit
  register pair takes a 32-bit slot.
- If bit 23 of N is set, bits 31:24 are first written to the bank's byte 0
  (a sub-bank select). Bank 0x102F is used this way.
"""

RIU_BASE = 0xA0000000
SUBBANK_FLAG = 1 << 23


def bus_address(reg: int) -> int:
    """Bus address of register byte `reg` (sub-bank bits ignored)."""
    n = reg & 0x7FFFFF
    return RIU_BASE + 2 * n - (n & 1)


def subbank(reg: int) -> int | None:
    return reg >> 24 if reg & SUBBANK_FLAG else None


def bank(reg: int) -> int:
    """The register's bank (sub-bank bits dropped)."""
    return (reg & 0x7FFFFF) >> 8
