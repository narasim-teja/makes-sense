"""The firmware's register accessors, and every register access it makes.

The accessors, read from their code: `0x4091` writes and `0x4025` reads one
byte at the RIU address of register N (`mt9700.riu.bus_address`). The base
is a pointer at 0xB0001208, set once to 0xA0000000 by the start-up code at
0x47C19. The other accessors are built on those two.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from aeon.program import CallSite, Program

RIU_BASE_POINTER = 0xB0001208


@dataclass(frozen=True)
class Accessor:
    name: str
    writes: bool
    width: int  # bytes
    masked: bool  # takes (reg, value, mask)


# Function entry -> what it does. Arguments: r3 = register, r4 = value, r5 = mask.
ACCESSORS = {
    0x4025: Accessor("read8", False, 1, False),
    0x4136: Accessor("read16", False, 2, False),
    0x4091: Accessor("write8", True, 1, False),
    0x4167: Accessor("write16", True, 2, False),
    0x4192: Accessor("write8_masked", True, 1, True),
    0x4247: Accessor("write16_masked", True, 2, True),
}


@dataclass(frozen=True)
class Access:
    at: int  # call address
    function: int | None  # entry of the calling function
    accessor: Accessor
    reg: int
    value: int | None
    mask: int | None


def _access(site: CallSite, acc: Accessor) -> Access | None:
    reg = site.arg(0)
    if reg is None:
        return None
    value = site.arg(1) if acc.writes else None
    return Access(site.ins.addr, site.caller, acc, reg, value, site.arg(2) if acc.masked else None)


def accesses(program: Program) -> Iterator[Access]:
    """Every accessor call whose register number is a known constant."""
    for entry, acc in ACCESSORS.items():
        for site in program.call_sites.get(entry, []):
            if (a := _access(site, acc)) is not None:
                yield a


def accesses_in(program: Program, entry: int, args: Mapping[int, int]) -> list[Access]:
    """Register accesses the function at `entry` makes when called with `args`
    (register -> value), in address order. Unresolved ones are left out."""
    out = []
    for site in program.calls_from(entry, args):
        acc = ACCESSORS.get(site.ins.targets[0])
        if acc is not None and (a := _access(site, acc)) is not None:
            out.append(a)
    return out
