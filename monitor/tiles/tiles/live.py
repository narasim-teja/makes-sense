"""Palette groups made for the moment, for the worlds' picture.

A cell shows four colours: one of the palette's groups (tiles.canvas). Groups fitted beforehand draw the cells met often; what
meets by chance (the sun behind a cloud's edge, a fox before a bush at the shore) would need its own four, and no fitted group has
them. So the last LIVE of the palette's groups hold nothing fitted. A cell the others draw badly is given one of them, with the
four of its own inks that draw it best, for as long as a cell shows it; any other cell may use it too.

A group is never changed while a cell on screen shows it, as a glyph's slot never is. When none is free, a cell that would gain
clearly more than the group gaining least has that one cleared: the cells that show it are drawn again without it in the next
frame, and in the one after it is free.

What a cell gets depends on what was drawn before it. The chip draws a cell again when what it is made of has changed, which is
sometimes no pixel of it: show() is told of those (also), and then gives what the chip does."""

from dataclasses import dataclass, field

import numpy as np

from . import canvas
from .landscape import I

LIVE = 12  # of the canvas.GROUPS groups
FIXED = canvas.GROUPS - LIVE  # the fitted ones, which come first
WORTH = 14000  # what a cell's cost must fall by for a group of its own: some px of an animal clearly off (lower, and still
# scenery takes the groups first, and colours change more often)
CLAIMS = 6  # quarters of the least gain a cell must gain over to have that group cleared
WEIGHED = 12  # a cell's commonest inks, among which its four are looked for
PASSING = I[
    "RAIN"
]  # lies over everything, a few px a cell, and is elsewhere in a moment: no cell is given a group for it


def own(h: np.ndarray, groups: canvas.Groups) -> np.ndarray:
    """Four inks for a cell with this histogram: one after another, that which lowers its cost the most (of equals the commoner,
    then the lower), among its WEIGHED commonest. One with fewer has its first again."""
    those = [i for i in np.argsort(-h, kind="stable")[:WEIGHED] if h[i]]
    d = groups.dist[np.ix_(those, those)]
    count = (h * groups.own)[those]
    least, out = np.full(len(those), 1 << 16), []
    for _ in range(min(canvas.PER, len(those))):
        cost = (count[:, None] * np.minimum(least[:, None], d)).sum(0)
        cost[out] = 1 << 40
        out.append(int(cost.argmin()))
        least = np.minimum(least, d[:, out[-1]])
    out += out[:1] * (canvas.PER - len(out))
    return np.array(those)[out]


@dataclass
class Display(canvas.Display):
    """A canvas whose groups are FIXED fitted ones and LIVE made as they are needed."""

    made: np.ndarray = field(default_factory=lambda: np.zeros((LIVE, canvas.PER), np.int64))
    gain: list = field(default_factory=lambda: [0] * LIVE)  # what each was made for; 0: free
    pick: list = field(default_factory=lambda: [0] * canvas.CELLS)  # the group each cell shows
    clearing: set = field(default_factory=set)  # those no cell may take, so that they come free

    def entries(self) -> np.ndarray:
        return np.concatenate([self.groups.inks, self.made])

    def _open(self) -> None:
        shown = set(self.pick)
        self.gain = [g if FIXED + k in shown else 0 for k, g in enumerate(self.gain)]
        self.clearing = {k for k in self.clearing if self.gain[k]}
        for c in range(canvas.CELLS):
            if self.pick[c] - FIXED in self.clearing:
                self.hash[c] = None

    def values(self, group: int) -> np.ndarray:
        """The value every ink takes under a group."""
        if group < FIXED:
            return self.groups.near[group]
        inks = self.made[group - FIXED]  # one it holds is itself, whatever else is of its colour
        return (self.groups.dist[:, inks] - (np.arange(len(self.groups.dist))[:, None] == inks)).argmin(1)  # fmt: skip

    def _draws(self, c: int, h: np.ndarray):
        """(the group cell c is drawn with, each ink's value under it, whether it is to be drawn again)"""
        g = self.groups
        cost_of = lambda inks: int((h * g.own) @ g.dist[:, inks].min(1))
        most = h.argmax()
        akin = lambda inks: g.dist[most, inks].min() <= g.akin
        best = int(canvas.choose(g, h[None])[0])
        h = h.copy()
        h[PASSING] = 0
        cost = int((h * g.own) @ (g.cost[best] // g.weight))
        if cost <= WORTH:
            return best, self.values(best), False  # drawn well enough: it needs none of the others
        for k in range(LIVE):
            if self.gain[k] and k not in self.clearing and akin(self.made[k]):
                its = cost_of(self.made[k])
                if its < cost:
                    best, cost = FIXED + k, its
        rivals = [k for k in range(LIVE) if k not in self.clearing]
        if not rivals:
            return best, self.values(best), False
        least = min(rivals, key=lambda k: (self.gain[k], k))  # a free one, if there is any
        bar, again = max(WORTH, self.gain[least] * CLAIMS // 4), False
        if cost > bar:
            inks = own(h, g)
            gain = cost - cost_of(inks)
            if gain > bar and akin(inks):
                if self.gain[least]:
                    self.clearing.add(least)
                    again = True
                else:
                    self.made[least], self.gain[least] = inks, gain
                    best = FIXED + least
        return best, self.values(best), again

    def _drew(self, c: int, group: int, again: bool) -> None:
        self.pick[c] = group
        if again:
            self.hash[c] = None


def picture(display: Display, ink: np.ndarray, colours: np.ndarray) -> np.ndarray:
    """What the panel shows of these inks as the display last drew them (H x W x 3)."""
    entries = display.entries()[display.pick]  # each cell's four
    ci = canvas.cells(ink)
    values = np.stack([display.values(p) for p in display.pick])
    shown = np.take_along_axis(entries, np.take_along_axis(values, ci, 1), 1)
    return colours[canvas.whole(shown)]
