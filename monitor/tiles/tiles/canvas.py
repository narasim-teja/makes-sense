"""The picture on the monitor's overlay (OSD): inks to 4-colour cells, and the order the chip writes them in.

The OSD cell at 2 bpp shows four colours: a group of four palette entries chosen by its attribute. So the palette is cut into
GROUPS groups of four inks (fitted to many moments of a world, tiles.palette), and each 12 x 18 cell takes, among the groups
that hold its commonest ink (Groups.candidates), the one whose inks draw it best: each pixel's ink becomes the group's nearest
ink, the cost of a cell under a group is the pixels' summed colour distance. A frame's palette is each group's four inks in
this moment's light (tiles.light), so the picture never needs redrawing for the time of day. A cell whose inks are what they
were (by a hash of them) is left as it is.

Slots: a cell whose pixels are all one value shows one of four shared solid glyphs; any other cell owns a private
2-bpp glyph. A changed cell's new glyph goes into a free slot first, then the cell is pointed at it, then its old
slot is freed: no slot is ever written while a cell on screen shows it, which would show as fragments. How a cell
is told its code and its group is the display's business (tiles/c/display.h).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .landscape import CH, COLS, CW, ROWS

GROUPS = 64
PER = 4
CELLS = COLS * ROWS
GLYPH_BYTES = CW * CH * 2 // 8  # two bits a pixel


def distance(keys: np.ndarray) -> np.ndarray:
    """Colour distance of every two inks from their colours at some moments (inks x moments x 3): the squared RGB distance's
    mean over the moments, 16 times under it so that a cell's sum fits."""
    k = np.asarray(keys, np.int64)
    d = ((k[:, None] - k[None, :]) ** 2).sum((2, 3)) // (16 * k.shape[1])
    return np.minimum(d, 4095)


@dataclass(frozen=True)
class Groups:
    inks: np.ndarray  # GROUPS x PER inks
    near: np.ndarray  # GROUPS x inks: the value (0..3) an ink takes under the group
    cost: np.ndarray  # GROUPS x inks: the distance an ink's pixel costs under the group
    candidates: tuple  # an ink each: the groups a cell whose commonest ink this is chooses among (ascending)
    dist: np.ndarray  # inks x inks, and the akin and the weight, that these were made with
    akin: int
    weight: np.ndarray
    own: np.ndarray  # the weight where a cell is given four inks of its own (tiles.live)

    @staticmethod
    def of(
        inks: np.ndarray, dist: np.ndarray, akin: int = 0, weight: np.ndarray | None = None, own: np.ndarray | None = None
    ) -> "Groups":  # fmt: skip
        """akin: how far an ink may be from one a group holds for the group to be a candidate where that ink is commonest.
        weight: how much a pixel of each ink counts in a cell's cost (none: all alike); what may draw a cell does not ask it.
        own: how much where the cell may have four inks of its own (none: as much)."""
        inks, n = np.asarray(inks, np.int64), len(dist)
        d = dist[:, inks]  # inks x G x PER
        near = d.argmin(2).T  # G x inks (ties: the first)
        cost = d.min(2).T
        holding = [
            tuple(g for g in range(len(inks)) if i in inks[g] or (akin and cost[g][i] <= akin))
            for i in range(n)
        ]
        held = [i for i in range(n) if holding[i]]
        # an ink no group holds stands in for the nearest one some group does (ties: the lower ink)
        alias = [i if holding[i] else min(held, key=lambda j: (dist[i, j], j)) for i in range(n)]
        weight = np.ones(n, np.int64) if weight is None else np.asarray(weight, np.int64)
        cost = cost * weight
        assert cost.max() < 2**16, "a cost is half a word of the chip's"
        return Groups(
            inks,
            near.astype(np.int64),
            cost.astype(np.int64),
            tuple(holding[a] for a in alias),
            np.asarray(dist, np.int64),
            akin,
            weight,
            weight if own is None else np.asarray(own, np.int64),
        )

    @staticmethod
    def load(path: Path, name: str, **how) -> "Groups":
        return Groups.of(np.array(json.loads(path.read_text())[name]), **how)


def cells(ink: np.ndarray) -> np.ndarray:
    """H x W inks as CELLS x (CH * CW), cells in raster order, each cell's pixels in raster order."""
    return ink.reshape(ROWS, CH, COLS, CW).transpose(0, 2, 1, 3).reshape(CELLS, CH * CW)


def whole(cell_px: np.ndarray) -> np.ndarray:
    """cells() undone: CELLS x (CH * CW) as H x W."""
    return cell_px.reshape(ROWS, COLS, CH, CW).transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)


def histograms(cell_inks: np.ndarray, n: int) -> np.ndarray:
    """Each cell's pixels of each of n inks."""
    out = np.zeros((len(cell_inks), n), np.int64)
    np.add.at(out, (np.repeat(np.arange(len(cell_inks)), cell_inks.shape[1]), cell_inks.ravel()), 1)
    return out


def choose(groups: Groups, hist: np.ndarray) -> np.ndarray:
    """Each cell's group: among the candidates of its commonest ink (the lowest ink on a tie), the least total cost
    (the lowest group on a tie)."""
    top = hist.argmax(1)
    out = np.zeros(len(hist), np.int64)
    for t in np.unique(top):
        cand, those = np.array(groups.candidates[t]), top == t
        out[those] = cand[(hist[those] @ groups.cost[cand].T).argmin(1)]
    return out


def commonest(hists: np.ndarray) -> np.ndarray:
    """The groups these cells suggest: each one's PER commonest inks."""
    order = np.argsort(-hists, 1, kind="stable")[:, :PER]
    return np.unique(np.sort(order, 1), axis=0)


def greedy(per_cand: np.ndarray, n: int) -> list[int]:
    """n candidates, each the one that lowers the cells' total cost most after those before it (per_cand: cells x candidates)."""
    best = np.full(len(per_cand), 10**12, per_cand.dtype)  # over any cell's cost
    chosen = []
    for _ in range(n):
        chosen.append(int(np.maximum(best[:, None] - per_cand, 0).sum(0).argmax()))
        best = np.minimum(best, per_cand[:, chosen[-1]])
    return chosen


def fnv(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def glyph(values: np.ndarray) -> bytes:
    """A cell's 216 values (0..3) in raster order, four a byte, the first in its top bits."""
    v = np.asarray(values, np.int64).reshape(-1, 4)
    return (v @ [64, 16, 4, 1]).astype(np.uint8).tobytes()


@dataclass
class Frame:
    palette: np.ndarray  # GROUPS * PER x 3 entries, in entry order
    ops: list  # in order: ("load", code, bytes) before ("cell", cell, code, group) that shows it


@dataclass
class Display:
    """What the OSD holds between frames (as the C keeps it): each cell's code and the hash of what it shows, and
    the free private slots. codes: the 2-bpp codes it may use, in order (even), the PER solids first, then the
    private pool."""

    codes: tuple
    groups: Groups
    code: list = field(default_factory=lambda: [-1] * CELLS)
    hash: list = field(default_factory=lambda: [0] * CELLS)
    free: list = field(default_factory=list)

    def __post_init__(self):
        self.solids = list(self.codes[:PER])
        self.free = sorted(self.codes[PER:])  # kept sorted: the lowest free first

    def setup(self) -> list:
        """The solid glyphs, loaded once (and again whenever the firmware has had the font RAM)."""
        return [(self.solids[v], glyph(np.full(CH * CW, v))) for v in range(PER)]

    # what a display may have besides (tiles.live): its groups' inks, what it does before a frame's cells, how a cell of this
    # histogram is drawn (its group, each ink's value, whatever _drew is told), and what it keeps once it is

    def entries(self) -> np.ndarray:
        return self.groups.inks

    def _open(self) -> None: ...

    def _draws(self, c: int, h: np.ndarray):
        g = int(choose(self.groups, h[None])[0])
        return g, self.groups.near[g], None

    def _drew(self, c: int, group: int, note) -> None: ...

    def show(self, ink: np.ndarray, colours: np.ndarray, also=()) -> Frame:
        """The frame of these inks, each ink in its colour (inks x 3). also: cells to draw again though none of theirs changed."""
        self._open()
        ci = cells(ink)
        hist = histograms(ci, len(colours))
        ops = []
        for c in range(CELLS):
            h = fnv(bytes(ci[c].astype(np.uint8)))
            if self.code[c] >= 0 and h == self.hash[c] and c not in also:
                continue  # the same inks: the same group and glyph
            g, near, note = self._draws(c, hist[c])
            vals = near[ci[c]]
            solid = bool((vals == vals[0]).all())
            data = None if solid else glyph(vals)
            old = self.code[c]
            if solid:
                new = self.solids[int(vals[0])]
            elif not self.free:
                continue  # no free slot: the cell waits a frame
            else:
                new = self.free.pop(0)
                ops.append(("load", new, data))
            ops.append(("cell", c, new, g))
            self.code[c], self.hash[c] = new, h
            self._drew(c, g, note)
            if old >= 0 and old not in self.solids:
                self._release(old)
        return Frame(colours[self.entries().reshape(-1)], ops)

    def _release(self, code: int) -> None:
        lo, hi = 0, len(self.free)
        while lo < hi:
            mid = (lo + hi) >> 1
            if self.free[mid] < code:
                lo = mid + 1
            else:
                hi = mid
        self.free.insert(lo, code)
