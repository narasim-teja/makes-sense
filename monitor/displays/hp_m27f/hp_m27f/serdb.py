"""Register steps, as `serdb run` (probes/serdb.swift) takes them from a file: one a line. Nothing here reaches a monitor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Write:
    """`reg` = (reg & ~mask) | value, read-modify-write when mask is not 0xFF."""

    reg: int
    value: int
    mask: int = 0xFF

    def line(self) -> str:
        if self.mask == 0xFF:
            return f"w {self.reg:06x} {self.value:02x}"
        return f"m {self.reg:06x} {self.value:02x} {self.mask:02x}"


@dataclass(frozen=True)
class Read:
    reg: int
    n: int

    def line(self) -> str:
        return f"r {self.reg:06x} {self.n}"


@dataclass(frozen=True)
class Wait:
    """Wait until `reg` reads 0, for at most `ms` (serdb fails the run otherwise)."""

    reg: int
    ms: int = 2000

    def line(self) -> str:
        return f"z {self.reg:06x} {self.ms}"


Step = Write | Read | Wait


def script(steps: list[Step]) -> str:
    return "".join(s.line() + "\n" for s in steps)
