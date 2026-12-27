"""Stretches of RAM, and how areas are laid in them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Area:
    at: int
    size: int

    @property
    def end(self) -> int:
        return self.at + self.size


@dataclass(frozen=True)
class Regions:
    """The four stretches of free RAM the program is laid in (tiles.chip.plan; plan.needs() has the bytes each must hold, some 22 KB
    in all). They may lie anywhere, each on a word, and need not be 0 at first. An address is whatever the display's GRAM takes
    (eco_net.h). The shared C's own statics are not in them: display.h says how many bytes those are."""

    world: (
        Area  # the world and what the program keeps of it: it must last from one tick to the next
    )
    slots: Area  # a step's words for each animal
    shared: Area  # what every part of a step reads
    work: Area  # the rest of a step, stage after stage; past it the picture's tables, which must last too

    @staticmethod
    def one(at: int, sizes: dict[str, int]) -> "Regions":
        """The four one after another from `at`, for a display whose free RAM is one stretch."""
        return Regions(**in_turn(at, *sizes.items()))


def whole(n: int) -> int:
    """n bytes rounded up to words."""
    return -(-n // 4) * 4


def in_turn(start: int, *sizes: tuple[str, int]) -> dict[str, Area]:
    """Areas one after another from `start`, each on a word."""
    out, at = {}, start
    for name, n in sizes:
        out[name] = Area(at, n)
        at += whole(n)
    return out


def after(base: int, *items: tuple[str, int, tuple[str, ...]]) -> dict[str, Area]:
    """Areas placed in order, each past the end of the ones it names (at `base` if it names none)."""
    out: dict[str, Area] = {}
    for name, n, those in items:
        out[name] = Area(whole(max((out[a].end for a in those), default=base)), n)
    return out
