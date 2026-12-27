"""The model of the worlds (tiles.ecosystem, its teacher), one network for every climate.

It is told a world's climate and species only as numbers (Climate, Traits), beside the state, the clocks as phases, the
button and the step's draws. What it learns is every change and every decision:

- the weather: a network over the globals, with a context for the rest;
- the columns: the step's third of them, a convolution along the land;
- the creatures: a network a slot over what the creature senses (Senses: how far to the nearest that hunts it, that it
  hunts, and of its kind; exact comparisons, so the order of the slots cannot matter), in two passes: what it does (mode,
  heading, move, energy, bite), then, read off where everyone now is, what becomes of it (caught, dead or gone, a parent).

What the world is, not how it behaves, is structure (`Student.step`): a bite comes off the plant it was taken from, a
newborn stands beside its parent in the first free slot, a caught animal is gone a step later. Every event is one slot's
decision. Decisions are drawn (choose), so rare events keep their rates.
"""

import itertools
import math
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import ecosystem as eco
from . import garden
from .dynamics import encode_noise, fine

WIDTH, CONTEXT = 64, 32
WEATHER = (
    128  # the weather's network's width: its slow rates set the climate, and it runs once a step
)
COLS, SLOTS = eco.COLS, eco.SLOTS
THIRD = -(-COLS // eco.THIRDS)
MODES = 4  # a creature's own choice: CAUGHT is the prey's fate
RARE = 20.0  # training weighs a rare event this much more; choose takes it back out
LEVELS = 16
ROOT_RAMP = 0.004  # growth either side of eco.ROOT over which a plant is told to be near its death
HUNGER_LEAST = 0.02  # added to a species' hunger in the unit of what it spends (spends)


@dataclass
class State:
    """B worlds as tensors: eco.Worlds' arrays, the clocks' phases, the third that moves, the button and the draws."""

    climate: torch.Tensor
    traits: torch.Tensor
    ground: torch.Tensor
    glob: torch.Tensor  # rain, wind, warmth, water (px / garden.H)
    column: torch.Tensor
    creature: torch.Tensor
    phase: torch.Tensor  # B x 2: day, year
    third: torch.Tensor  # B
    action: torch.Tensor
    noise: torch.Tensor

    @staticmethod
    def of(w: eco.Worlds, action: np.ndarray, device="cpu") -> "State":
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        return State(
            t(w.climate), t(w.traits), t(w.ground), t(np.stack([w.rain, w.wind, w.warmth, w.water / garden.H], 1)),
            t(w.column), t(w.creature), t(np.stack([eco.day_phase(w), eco.year_phase(w)], 1)),
            torch.as_tensor(w.t % eco.THIRDS, device=device), torch.as_tensor(action, device=device), t(eco.noise(w.seed, w.t)),
        )  # fmt: skip

    def write(self, w: eco.Worlds) -> None:
        """Puts the state into w (its clock is the caller's)."""
        g = self.glob.cpu().double().numpy()
        w.rain, w.wind, w.warmth, w.water = g[:, 0], g[:, 1], g[:, 2], g[:, 3] * garden.H
        w.column = self.column.cpu().double().numpy()
        w.creature = self.creature.cpu().double().numpy()


def moves(s: State) -> torch.Tensor:
    """The columns this step moves (B x COLS)."""
    third = torch.as_tensor(eco.THIRD, device=s.third.device)
    return third[None] == s.third[:, None]


def thermometer(v: torch.Tensor) -> torch.Tensor:
    """A value in [0, 1] as LEVELS ramps, so a threshold anywhere in it is near an edge of the input."""
    k = torch.arange(LEVELS, device=v.device) / LEVELS
    return ((v[..., None] - k) * LEVELS).clamp(0, 1)


def ramp(v: torch.Tensor, width: float) -> torch.Tensor:
    return (v / width).clamp(-1, 1)


def nearest(x: torch.Tensor, who: torch.Tensor):
    """eco._nearest: (signed gap, 0 where none; whether there is one; its index)."""
    gap = x[:, None, :] - x[:, :, None]
    far = torch.where(who, gap.abs(), torch.inf)
    d, j = far.min(2)
    some = torch.isfinite(d)
    return torch.where(some, torch.gather(gap, 2, j[..., None])[..., 0], 0.0), some, j


@dataclass
class Senses:
    traits: torch.Tensor  # B x SLOTS x traits
    alive: torch.Tensor  # those not caught the step before
    caught: torch.Tensor
    eats: torch.Tensor  # B x SLOTS x SLOTS: i could eat j
    meal: torch.Tensor  # what a caught prey brings this slot
    at: torch.Tensor  # its column
    features: torch.Tensor


def _trait(traits, name):
    return traits[..., eco.TRAIT[name]]


def _under(ground, water):
    """Ground lines against the lake, as ramps about garden.SHORE and garden.DROWN (px / H in)."""
    px = (ground - water) * garden.H
    return torch.stack([(px - 0.5).clamp(0, 1), (px - 2.5).clamp(0, 1), (px / 20).clamp(-1, 1)], -1)


def sense(s: State) -> Senses:
    cr = s.creature
    n = cr.shape[0]
    b = torch.arange(n, device=cr.device)[:, None]
    who = cr[..., eco.WHO].long()
    traits = s.traits[b, who]
    x, mode = cr[..., eco.X], cr[..., eco.MODE].long()
    there = cr[..., eco.ALIVE] > 0.5
    caught = there & (mode == eco.CAUGHT)
    alive = there & ~caught
    hunts, flies = _trait(traits, "hunts") > 0.5, _trait(traits, "flies") > 0.5
    size = _trait(traits, "size")
    eats = (
        hunts[:, :, None]
        & ~(hunts | flies)[:, None, :]
        & (size[:, None, :] < eco.PREY_RATIO * size[:, :, None])
    )
    # a caught prey feeds the nearest that could eat it
    _, some, eater = nearest(x, eats.transpose(1, 2) & there[:, None, :])
    fed = (caught & some).float()
    meal = torch.zeros_like(x).scatter_add_(1, eater, fed * size) / size.clamp_min(0.01)
    both = alive[:, :, None] & alive[:, None, :]
    energy = (cr[..., eco.ENERGY] + eco.MEAL * meal).clamp(max=1)
    hungry = energy < eco.PEACE
    hidden = (x < eco.COVER) | (x > eco.W - eco.COVER)
    same = who[:, :, None] == who[:, None, :]
    apart = ~torch.eye(SLOTS, dtype=torch.bool, device=cr.device)
    sight = _trait(traits, "sight") * eco.SIGHT
    found = [
        nearest(x, both & eats.transpose(1, 2) & hungry[:, None, :]),
        nearest(x, both & eats & ~hidden[:, None, :]),
        nearest(x, both & same & apart),
    ]
    near = []
    for gap, some, _ in found:
        d = torch.where(some, gap.abs(), 2.0 * eco.W)
        edges = [ramp(d - k * sight, 20.0) for k in (0.6, 0.7, 1.0)]
        near.append(
            torch.stack(
                [
                    some.float(),
                    torch.sign(gap) * some,
                    d.clamp(max=eco.W) / eco.W,
                    *edges,
                    ramp(d - 60, 20.0),
                ],
                -1,
            )
        )
    at = (x / eco.COLUMN).floor().long().clamp(0, COLS - 1)
    here = s.column[b, at]
    beside = torch.stack([(at + k).clamp(0, COLS - 1) for k in (-2, -1, 0, 1, 2)], -1)
    land = _under(s.ground[b[..., None], beside] / garden.H, s.glob[:, 3][:, None, None]).flatten(2)
    kinds = F.one_hot(who, eco.SPECIES).bool() & alive[..., None]
    lacks = (~kinds.any(1)).float()[:, None].expand(-1, SLOTS, -1)
    free = ~there
    # whether another slot is free before this one: a free slot's own business, or the slots' order would leak
    rank = (torch.cumsum(free.float(), 1) - free.float()).clamp(max=1) * free
    u = s.noise[:, eco.NOISE_GLOBAL + COLS * eco.NOISE_COLUMN :].view(n, SLOTS, eco.NOISE_SLOT)
    many = alive.float().sum(1, keepdim=True)
    f = torch.cat(
        [
            alive[..., None].float(), free[..., None].float(), rank[..., None], lacks, traits * alive[..., None],
            cr[..., eco.DIR : eco.DIR + 1], thermometer(energy) * alive[..., None], F.one_hot(mode.clamp(max=3), 4).float() * alive[..., None],
            (here[..., eco.GROWTH, None] * 10).clamp(0, 1), fine(here[..., eco.GROWTH]), here[..., [eco.KIND, eco.SNOW]] / torch.tensor([4.0, 1.0], device=x.device),
            (x / eco.COLUMN - at)[..., None], land, ramp(torch.stack([x - 20, eco.W - 20 - x, x - eco.COVER, eco.W - eco.COVER - x], -1), 20.0),
            *near, encode_noise(u), ramp(many - (SLOTS - eco.ROOM - 0.5), 1.0)[:, None].expand(-1, SLOTS, -1),
        ],
        -1,
    )  # fmt: skip
    return Senses(traits, alive, caught, eats, meal, at, f)


class Rounded:
    """A layer that can compute as the chip will: with `rounding` on, its weights are integers of 8 bits a row (16 where
    `wide`: int8 there biases slow rates), each with its input's unit folded in as on the chip
    (`reads`, which ecointeger.align sets: rounded in any other unit, training never meets the chip's errors), and a hidden layer's outputs, after their ReLU, 8 bits a
    channel over `top`, the most it was seen to reach. Gradients pass through the rounding as if it were not there."""

    def prepare(self, inputs: int, outputs: int, hidden: bool, wide: bool) -> None:
        self.hidden, self.wide, self.rounding, self.watching = hidden, wide, False, False
        self.register_buffer("top", torch.zeros(outputs))
        self.register_buffer("reads", torch.ones(inputs), persistent=False)  # follows from the tops

    def used_weight(self) -> torch.Tensor:
        if not self.rounding:
            return self.weight
        most = 32767 if self.wide else 127
        reads = self.reads.view(1, -1, *[1] * (self.weight.dim() - 2))
        folded = self.weight.detach() * reads
        unit = folded.flatten(1).abs().amax(1).clamp_min(1e-12) / most
        unit = unit.view(-1, *[1] * (self.weight.dim() - 1))
        return self.weight + (torch.round(folded / unit) * unit / reads - self.weight).detach()

    def finish(self, out: torch.Tensor, channel: int) -> torch.Tensor:
        if not self.hidden:
            return out
        out = F.relu(out)
        if self.watching:
            others = [d for d in range(out.dim()) if d != channel % out.dim()]
            self.top.copy_(torch.maximum(self.top, out.detach().amax(others)))
        if not self.rounding:
            return out
        # a channel that never fired gets a hundredth of the layer's range (so in ecointeger)
        unit = self.top.clamp_min(self.top.max() / 100) / 255
        unit = unit.view(-1, *[1] * (out.dim() - 1 - channel % out.dim()))
        return out + (torch.round(out / unit).clamp(max=255) * unit - out).detach()


class Dense(Rounded, nn.Linear):
    def __init__(self, i: int, o: int, hidden: bool = True, wide: bool = False):
        nn.Linear.__init__(self, i, o)
        self.prepare(i, o, hidden, wide or not hidden)

    def forward(self, x):
        return self.finish(F.linear(x, self.used_weight(), self.bias), -1)


class Along(Rounded, nn.Conv1d):
    """A convolution along the land, 3 columns wide."""

    def __init__(self, i: int, o: int):
        nn.Conv1d.__init__(self, i, o, 3, padding=1)
        self.prepare(i, o, True, False)

    def forward(self, x):
        return self.finish(F.conv1d(x, self.used_weight(), self.bias, padding=1), 1)


def _mlp(*sizes, wide: bool = False, ends: bool = True) -> nn.Sequential:
    """Dense layers, the last without a ReLU if it `ends` (an output)."""
    last = len(sizes) - 2
    return nn.Sequential(
        *(
            Dense(i, o, hidden=k < last or not ends, wide=wide)
            for k, (i, o) in enumerate(itertools.pairwise(sizes))
        )
    )


# the outputs: slices of each head
GLOB = 4
DO = {"mode": slice(0, 4), "turn": slice(4, 6), "move": 6, "spend": 7, "bite": 8}
FATE = {"caught": slice(0, 2), "gone": slice(2, 4), "parent": slice(4, 6)}
COME = {"who": slice(0, 1 + eco.SPECIES), "side": slice(5, 7)}
COL = {"moist": 0, "snow": 1, "growth": 2, "health": 3}
# typical sizes of a step's change: what the outputs are in
SCALE_GLOB = (0.02, 0.012, 0.004, 0.0002)
SCALE_COL = (0.004, 0.002, 0.003, 0.005)
BITE = eco.BITE


def spends(se: "Senses") -> torch.Tensor:
    """The unit of a creature's change of energy: its own kind's hunger, so that a slow one's is as finely told as a
    quick one's (in one unit for all, int8 left the desert's hunters a third too many)."""
    return eco.HUNGER * (HUNGER_LEAST + _trait(se.traits, "hunger"))


class Student(nn.Module):
    def __init__(self, probe: State):
        """probe: any state, for the inputs' sizes."""
        super().__init__()
        self.register_buffer("scale_glob", torch.tensor(SCALE_GLOB))
        self.register_buffer("scale_col", torch.tensor(SCALE_COL))
        shared = CONTEXT + self._common(probe).shape[1]
        weather = self._common(probe).shape[1] + self._pooled(probe).shape[1]
        self.glob = _mlp(weather, WEATHER, WEATHER, GLOB + CONTEXT, wide=True)
        cols = self._columns(probe).shape[2] + shared
        self.col1, self.col2 = Along(cols, WIDTH), Along(WIDTH, WIDTH)
        self.col_out = Dense(WIDTH, len(COL), hidden=False)
        # the next kind reads the plant's next growth and health, whose falling under a threshold is its death
        self.col_kind = _mlp(WIDTH + 9, WIDTH // 2, 5)
        self.body = _mlp(sense(probe).features.shape[2] + shared, WIDTH, WIDTH, WIDTH, ends=False)
        self.do = _mlp(WIDTH, WIDTH, 9)
        self.come = _mlp(WIDTH, WIDTH, 7)
        self.fate = _mlp(WIDTH + LEVELS + 5 + eco.NOISE_SLOT * 2, WIDTH, WIDTH, 6)

    def rounded(self, name: str, on: bool) -> None:
        """Sets `rounding` or `watching` in every layer."""
        for layer in self.modules():
            if isinstance(layer, Rounded):
                setattr(layer, name, on)

    @staticmethod
    def _common(s: State) -> torch.Tensor:
        a = 2 * math.pi * s.phase
        day = 0.5 - 0.6 * torch.cos(a[:, 0])
        clock = torch.cat(
            [
                torch.sin(a),
                torch.cos(a),
                day.clamp(0, 1)[:, None],
                ramp(day[:, None] - 0.25, 0.05),
                ramp(day[:, None] - 0.6, 0.05),
            ],
            1,
        )
        press = F.one_hot(s.action, len(garden.ACTIONS)).float()
        cold = ((s.glob[:, 2:3] - eco.FROST) * 4).clamp(-1, 1)
        return torch.cat(
            [s.glob, cold, s.climate, clock, press, encode_noise(s.noise[:, : eco.NOISE_GLOBAL])], 1
        )

    @staticmethod
    def _pooled(s: State) -> torch.Tensor:
        """What the weather's network reads besides: the lake against its bounds, and the products its slow rates are
        made of (how far each value stands from its climate's mean, the swing in this season, the storm in this draw)."""
        low = s.ground.max(1, keepdim=True).values / garden.H
        room = (low - s.glob[:, 3:4]) * garden.H
        c = {f.name: s.climate[:, k : k + 1] for k, f in enumerate(fields(eco.Climate))}
        rain, warmth = s.glob[:, 0:1], s.glob[:, 2:3]
        season = c["swing"] * -torch.cos(2 * math.pi * s.phase[:, 1:2])
        return torch.cat(
            [
                low, room / eco.LAKE_HIGH, ramp(room - eco.LAKE_LOW, 4.0), ramp(eco.LAKE_HIGH - room, 4.0), c["rain"] - rain, c["warmth"] - warmth, season,
                c["rain"] * season, c["storms"] * (2 * s.noise[:, 0:1] - 1), eco.SEA * c["sea"] / eco.LAKE_HIGH - room / eco.LAKE_HIGH,
            ],
            1,
        )  # fmt: skip

    @staticmethod
    def _columns(s: State) -> torch.Tensor:
        c = s.column
        n = c.shape[0]
        u = s.noise[:, eco.NOISE_GLOBAL : eco.NOISE_GLOBAL + COLS * eco.NOISE_COLUMN].view(
            n, COLS, eco.NOISE_COLUMN
        )
        mine = moves(s)
        pos = torch.linspace(-1, 1, COLS, device=c.device)[None].expand(n, -1)
        patch = torch.linspace(0, COLS - 1, COLS, device=c.device)[None]
        centre = (COLS / 2 + 17 * s.glob[:, 1:2] + 24 * (s.noise[:, 5:6] - 0.5)).clamp(5, COLS - 6)
        reach = ramp(
            garden.SEED_REACH - (patch - centre).abs(), 1.0
        )  # where a press sows (the wind carries it)
        return torch.cat(
            [
                F.one_hot(c[..., eco.KIND].round().long(), 5).float(), fine(c[..., eco.MOIST]), fine(c[..., eco.GROWTH]), thermometer(c[..., eco.GROWTH]),
                fine(c[..., eco.HEALTH]), fine(c[..., eco.SNOW]), _under(s.ground / garden.H, s.glob[:, 3:4]), encode_noise(u),
                mine[..., None].float(), pos[..., None], reach[..., None],
            ],
            2,
        )  # fmt: skip

    def _spread(self, x: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, shared[:, None].expand(-1, x.shape[1], -1)], 2)

    def forward(self, s: State) -> dict:
        common = self._common(s)
        g = self.glob(torch.cat([common, self._pooled(s)], 1))
        shared = torch.cat([g[:, GLOB:], common], 1)
        cols = self._spread(self._columns(s), shared).transpose(1, 2)
        h = self.col2(self.col1(cols)).transpose(1, 2)
        se = sense(s)
        body = self.body(self._spread(se.features, shared))
        return {
            "glob": g[:, :GLOB],
            "col": self.col_out(h),
            "land": h,
            "do": self.do(body),
            "come": self.come(body),
            "body": body,
            "senses": se,
        }

    def kinds(self, out: dict, s: State, growth, health) -> torch.Tensor:
        """Each column's next kind, given its plant's growth and health after the step's change (B x COLS x 5)."""
        under = _under(s.ground / garden.H, s.glob[:, 3:4])
        root = ramp(growth - eco.ROOT, ROOT_RAMP)[..., None]
        reads = torch.cat([out["land"], fine(growth)[..., 1:], root, fine(health), under], -1)
        return self.col_kind(reads)

    def fates(self, s: State, out: dict, x, energy, mode) -> torch.Tensor:
        """What becomes of each slot, given where everyone is after moving (B x SLOTS x 6)."""
        se = out["senses"]
        chased = (
            se.eats.transpose(1, 2)
            & (se.alive & (mode == eco.HUNT))[:, None, :]
            & se.alive[:, :, None]
        )
        gap, some, _ = nearest(x, chased)
        d = torch.where(some, gap.abs(), 2.0 * eco.W)
        edges = torch.stack(
            [
                some.float(),
                ramp(d - eco.CATCH, 2.0),
                ramp(d - eco.CATCH, 10.0),
                ramp(x + 60, 10.0),
                ramp(eco.W + 60 - x, 10.0),
            ],
            -1,
        )
        u = s.noise[:, eco.NOISE_GLOBAL + COLS * eco.NOISE_COLUMN :].view(-1, SLOTS, eco.NOISE_SLOT)
        return self.fate(torch.cat([out["body"], thermometer(energy), edges, encode_noise(u)], -1))

    @torch.no_grad()
    def step(self, s: State, draws: torch.Tensor) -> State:
        """The next state, its decisions drawn (draws: B x SLOTS + COLS x 6 uniforms); the caller moves the clocks."""
        o = self(s)
        se: Senses = o["senses"]
        cr = s.creature
        us, uc = draws[:, :SLOTS], draws[:, SLOTS:]
        # weather
        low = s.ground.max(1).values / garden.H
        lo = torch.stack([0 * low, 0 * low - 2, 0 * low, low - eco.LAKE_HIGH / garden.H], 1)
        hi = torch.stack([0 * low + 1, 0 * low + 2, 0 * low + 1, low - eco.LAKE_LOW / garden.H], 1)
        glob = torch.minimum(torch.maximum(s.glob + o["glob"] * self.scale_glob, lo), hi)
        # columns: the step's third
        c, co = s.column, o["col"]
        mine = moves(s)
        kind0 = c[..., eco.KIND].round().long()
        delta = co * self.scale_col
        growth = (c[..., eco.GROWTH] + delta[..., 2]).clamp(0, 1)
        health = (c[..., eco.HEALTH] + delta[..., 3]).clamp(0, 1)
        kind = choose(self.kinds(o, s, growth, health), kind0, uc[..., 0])
        stays, new = (kind > 0) & (kind0 > 0), (kind > 0) & (kind0 == 0)
        grown = torch.stack(
            [
                (c[..., eco.MOIST] + delta[..., 0]).clamp(0, 1), kind.float(),
                torch.where(stays, growth, torch.where(new, sprout_size(s), 0.0)),
                torch.where(stays, health, new.float()),
                (c[..., eco.SNOW] + delta[..., 1]).clamp(0, 1),
            ],
            -1,
        )  # fmt: skip
        column = torch.where(mine[..., None], grown, c)
        # creatures: what they do
        do = o["do"]
        alive = se.alive
        mode = choose(
            do[..., DO["mode"]], cr[..., eco.MODE].long().clamp(max=3), us[..., 0], rare=0.0
        )
        left = choose(do[..., DO["turn"]], (cr[..., eco.DIR] < 0).long(), us[..., 1], rare=0.0) == 1
        d = torch.where(left, -1.0, 1.0)
        x = cr[..., eco.X] + do[..., DO["move"]] * eco.RUN
        bite = (do[..., DO["bite"]] * BITE).clamp(0, BITE) * alive * (mode == eco.GRAZE)
        at = (x / eco.COLUMN).floor().long().clamp(0, COLS - 1)
        there = (torch.gather(column[..., eco.GROWTH], 1, at) - eco.STUB).clamp(min=0)
        bite = torch.minimum(bite, there)
        column[..., eco.GROWTH] = (column[..., eco.GROWTH].scatter_add(1, at, -bite)).clamp(min=0)
        energy = (cr[..., eco.ENERGY] + eco.MEAL * se.meal).clamp(max=1)
        energy = (energy + do[..., DO["spend"]] * spends(se) + bite * eco.FEEDS).clamp(0, 1)
        # what becomes of them
        fate = self.fates(s, o, x, energy, mode)
        event = lambda name, k: (
            alive & (choose(fate[..., FATE[name]], torch.zeros_like(mode), us[..., k]) == 1)
        )
        caught, gone = event("caught", 2), event("gone", 3)
        parent = event("parent", 4)
        gone = gone & ~caught
        lives = alive & ~gone
        parent = parent & lives & ~caught
        who, age = cr[..., eco.WHO], cr[..., eco.AGE] + 1
        mode = torch.where(caught, eco.CAUGHT, mode)
        # the first parent's young, into the first free slot
        free = ~lives & ~se.caught
        can = parent.any(1) & (free.sum(1) > eco.ROOM)
        p, f = parent.float().argmax(1), free.float().argmax(1)
        i = torch.nonzero(can).flatten()
        energy, x, who, d, lives, age, mode = (
            v.clone() for v in (energy, x, who, d, lives, age, mode)
        )
        born = torch.zeros_like(lives)
        born[i, f[i]] = True
        x[i, f[i]], who[i, f[i]], d[i, f[i]] = x[i, p[i]], who[i, p[i]], -d[i, p[i]]
        energy[i, p[i]] = energy[i, p[i]] - eco.BIRTH_COSTS
        energy[i, f[i]] = eco.BORN_WITH
        # wanderers
        come = o["come"]
        kind_in = choose(come[..., COME["who"]], torch.zeros_like(mode), us[..., 5])
        room = ~(cr[..., eco.ALIVE] > 0.5) & ~born
        comes = room & (kind_in > 0)
        side = torch.where(come[..., COME["side"]].argmax(-1) == 1, -1.0, 1.0)
        species = (kind_in - 1).clamp(min=0)
        inset = torch.where(species == eco.FLYER, -10.0, float(eco.COVER))
        x = torch.where(comes, eco.W / 2 - side * (eco.W / 2 - inset), x)
        who, d = torch.where(comes, species.float(), who), torch.where(comes, side, d)
        energy = torch.where(comes, eco.COMES_WITH, energy)
        fresh = born | comes
        lives = lives | fresh
        creature = torch.stack(
            [lives.float(), who, x, d, energy, torch.where(fresh, 0.0, age), torch.where(fresh, eco.GRAZE, mode).float()], -1
        ) * lives[..., None]  # fmt: skip
        return State(
            s.climate,
            s.traits,
            s.ground,
            glob,
            column,
            creature,
            s.phase,
            s.third,
            s.action,
            s.noise,
        )


def sprout_size(s: State) -> torch.Tensor:
    """A sprout's growth: a press's seedlings are bigger than the wind's."""
    sown = s.action == garden.ACTIONS.index("SEED")
    return torch.where(sown, garden.SEED_GROWTH, eco.SPROUT)[:, None].expand(-1, COLS)


def choose(logits, current, u, rare: float = RARE):
    """A class drawn by u from these logits. Training weighed a change from the `current` class `rare` times more, which shifts
    the odds of every change by 1 + rare: that is taken out first, so an event of probability p comes p of the time."""
    shift = torch.full_like(logits, -math.log(1 + rare))
    shift.scatter_(-1, current.clamp(0, logits.shape[-1] - 1)[..., None], 0.0)
    cum = torch.softmax(logits + shift, -1).cumsum(-1)
    return (cum < u[..., None]).sum(-1).clamp(max=logits.shape[-1] - 1)
