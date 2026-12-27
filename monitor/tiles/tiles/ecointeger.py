"""The model (tiles.ecomodel) in integers, as the chip runs it: the rule its C follows (tiles/c/eco_net.c). The arithmetic is tiles.integer's (Q24
values, 16-bit first-layer features each with its unit folded into the weights, 8-bit hidden activations, requantisation,
decisions drawn in the log domain); this module says what the model reads and writes.

Units: shares (rain, warmth, wind, energy, a column's moisture, growth, health and snow) at 2**24; places and heights in px at
2**16; climates and traits at 2**14; the clocks as turns of 2**16.
"""

from dataclasses import dataclass, fields
from fractions import Fraction

import numpy as np
import torch

from . import ecomodel, garden
from . import ecosystem as eco
from .ecomodel import COL, COME, DO, FATE, LEVELS, SLOTS
from .integer import (
    HIDDEN_U8,
    I16,
    LQ,
    ONE,
    WIDE,
    Group,
    Layer,
    Q,
    _first,
    _quant,
    cat,
    decide,
    feature_shifts,
    fine,
    hidden,
    noise,
    round_shift,
)

PX = 16  # px at 2**PX
TQ = 14  # climates, traits and sines at 2**TQ
P1, T1 = 1 << PX, 1 << TQ
RARE = round(np.log(1 + ecomodel.RARE) * 2**LQ)
SINE = np.round(np.sin(2 * np.pi * np.arange(4096) / 4096) * T1).astype(np.int64)
q24 = lambda v: round(v * ONE)
px = lambda v: round(v * P1)
# The rule's ratios in whole numbers. A size at 2**TQ is up to half a unit off, so prey must be smaller by more than that could make it.
PREY, PREDATOR = (
    Fraction(eco.PREY_RATIO).limit_denominator(100).as_integer_ratio()[::-1]
)  # prey * PREY < hunter * PREDATOR
PREY_SLACK = (PREY + PREDATOR) // 2 + 1
FEEDS, _of = Fraction(eco.FEEDS).as_integer_ratio()  # energy is bite * FEEDS >> FEEDS_SHIFT
FEEDS_SHIFT = _of.bit_length() - 1
assert _of == 1 << FEEDS_SHIFT, "a bite's energy is a shift on the chip"
ROOT_RAMP = q24(ecomodel.ROOT_RAMP)
HUNGER_LEAST = round(ecomodel.HUNGER_LEAST * T1)
DAY_SWING = round(0.6 * T1)  # of the daylight's cosine (ecosystem.daylight)


@dataclass
class Ints:
    """ecomodel.State in integers."""

    climate: torch.Tensor  # TQ
    traits: torch.Tensor  # TQ
    ground: torch.Tensor  # PX
    glob: torch.Tensor  # rain, wind, warmth: Q24; water: PX
    column: torch.Tensor  # moisture, kind, growth, health, snow: Q24, the kind whole
    creature: torch.Tensor  # alive, species, x (PX), direction, energy (Q24), age, mode
    turn: torch.Tensor  # day, year
    third: torch.Tensor
    action: torch.Tensor
    noise: torch.Tensor  # 24-bit

    @staticmethod
    def of(s: ecomodel.State) -> "Ints":
        i = lambda a, unit=1: torch.round(a.cpu().double() * unit).long()
        g, c, e = s.glob.cpu(), s.column.cpu(), s.creature.cpu()
        glob = torch.cat([i(g[:, :3], ONE), i(g[:, 3:].double() * garden.H, P1)], 1)
        column = i(c, ONE)
        column[..., eco.KIND] = i(c[..., eco.KIND])
        creature = i(e)
        creature[..., eco.X], creature[..., eco.ENERGY] = (
            i(e[..., eco.X], P1),
            i(e[..., eco.ENERGY], ONE),
        )
        return Ints(
            i(s.climate, T1), i(s.traits, T1), i(s.ground, P1), glob, column, creature, i(s.phase, 65536) & 0xFFFF,
            s.third.cpu().long(), s.action.cpu().long(), i(s.noise, ONE),
        )  # fmt: skip

    def state(self, like: ecomodel.State) -> ecomodel.State:
        f = lambda a, unit=1: (a.double() / unit).float()
        glob = torch.cat([f(self.glob[:, :3], ONE), f(self.glob[:, 3:], P1 * garden.H)], 1)
        column, creature = f(self.column, ONE), f(self.creature)
        column[..., eco.KIND] = self.column[..., eco.KIND].float()
        creature[..., eco.X], creature[..., eco.ENERGY] = (
            f(self.creature[..., eco.X], P1),
            f(self.creature[..., eco.ENERGY], ONE),
        )
        return ecomodel.State(
            like.climate,
            like.traits,
            like.ground,
            glob,
            column,
            creature,
            like.phase,
            like.third,
            like.action,
            like.noise,
        )


# ---- features: each as ecomodel has it, in integers (tests/test_ecointeger.py holds the two together)


def flag(m: torch.Tensor) -> Group:
    return Group.of(m.long(), 1.0, 1)


def ramp(v: torch.Tensor, width: int) -> Group:
    """ecomodel.ramp: v against +-width, both in v's unit."""
    return Group.of(v.clamp(-width, width), 1 / width, 1)


def thermometer(v: torch.Tensor) -> Group:
    step = ONE // LEVELS
    k = torch.arange(LEVELS) * step
    return Group.of((v[..., None] - k).clamp(0, step), 1 / step, 1)


def under(ground: torch.Tensor, water: torch.Tensor) -> Group:
    d = ground - water
    pair = torch.stack([(d - P1 // 2).clamp(0, P1), (d - 5 * P1 // 2).clamp(0, P1)], -1)
    return cat([Group.of(pair, 1 / P1, 1), ramp(d[..., None], 20 * P1)])


def sine(turn: torch.Tensor) -> torch.Tensor:
    """Of a turn at 2**16, between the table's 4096 steps by a line."""
    k, part = (turn >> 4) & 4095, turn & 15
    table = torch.as_tensor(SINE)
    a = table[k]
    return a + (((table[(k + 1) & 4095] - a) * part) >> 4)


def common(s: Ints) -> Group:
    sin, cos = sine(s.turn), sine(s.turn + 16384)
    day = T1 // 2 - ((cos[:, :1] * DAY_SWING) >> TQ)
    fifth = T1 // 20
    return cat(
        [
            Group.of(s.glob[:, :3], 2.0**-Q, [1, 2, 1]), Group.of(s.glob[:, 3:], 1 / (P1 * garden.H), 1),
            ramp(s.glob[:, 2:3] - q24(eco.FROST), ONE // 4), Group.of(s.climate, 1 / T1, 1), Group.of(torch.cat([sin, cos], 1), 1 / T1, 1),
            Group.of(day.clamp(0, T1), 1 / T1, 1), ramp(day - T1 // 4, fifth), ramp(day - round(0.6 * T1), fifth),
            flag(torch.nn.functional.one_hot(s.action, len(garden.ACTIONS))), noise(s.noise[:, : eco.NOISE_GLOBAL]),
        ]
    )  # fmt: skip


def pooled(s: Ints) -> Group:
    low = s.ground.max(1, keepdim=True).values
    room = low - s.glob[:, 3:]
    c = {f.name: s.climate[:, k : k + 1] for k, f in enumerate(fields(eco.Climate))}
    season = -((c["swing"] * sine(s.turn[:, 1:] + 16384)) >> TQ)
    storm = (c["storms"] * ((2 * s.noise[:, :1] - ONE) >> (Q - TQ))) >> TQ
    share = lambda v: Group.of(v, 1 / T1, 1)
    apart = lambda name, k: Group.of((c[name] << (Q - TQ)) - s.glob[:, k : k + 1], 2.0**-Q, 1)
    reach = 1 / (eco.LAKE_HIGH * P1)
    return cat(
        [
            Group.of(low, 1 / (P1 * garden.H), 1), Group.of(room, reach, 1), ramp(room - eco.LAKE_LOW * P1, 4 * P1), ramp(eco.LAKE_HIGH * P1 - room, 4 * P1),
            apart("rain", 0), apart("warmth", 2), share(season), share((c["rain"] * season) >> TQ), share(storm),
            Group.of(((eco.SEA * c["sea"]) << (PX - TQ)) - room, reach, 1),
        ]
    )  # fmt: skip


def mine(s: Ints) -> torch.Tensor:
    return torch.as_tensor(eco.THIRD)[None] == s.third[:, None]


def columns(s: Ints) -> Group:
    c, n = s.column, len(s.third)
    u = s.noise[:, eco.NOISE_GLOBAL : eco.NOISE_GLOBAL + eco.COLS * eco.NOISE_COLUMN].view(
        n, eco.COLS, -1
    )
    at = torch.arange(eco.COLS)[None]
    centre = (
        40 * P1
        + ((17 * s.glob[:, 1:2]) >> (Q - PX))
        + ((24 * (s.noise[:, 5:6] - ONE // 2)) >> (Q - PX))
    )
    reach = garden.SEED_REACH * P1 - ((at << PX) - centre.clamp(5 * P1, (eco.COLS - 6) * P1)).abs()
    return cat(
        [
            flag(torch.nn.functional.one_hot(c[..., eco.KIND], 5)), fine(c[..., eco.MOIST]), fine(c[..., eco.GROWTH]),
            thermometer(c[..., eco.GROWTH]), fine(c[..., eco.HEALTH]), fine(c[..., eco.SNOW]), under(s.ground, s.glob[:, 3:]), noise(u),
            flag(mine(s)[..., None]), Group.of((2 * at - (eco.COLS - 1)).expand(n, -1)[..., None], 1 / (eco.COLS - 1), 1), ramp(reach[..., None], P1),
        ]
    )  # fmt: skip


def nearest(x: torch.Tensor, who: torch.Tensor):
    """(signed gap, 0 where none; whether there is one; its index): the first of equals."""
    gap = x[:, None, :] - x[:, :, None]
    d, j = torch.where(who, gap.abs(), 1 << 40).min(2)
    some = d < 1 << 40
    return torch.where(some, torch.gather(gap, 2, j[..., None])[..., 0], 0), some, j


@dataclass
class Senses:
    traits: torch.Tensor
    alive: torch.Tensor
    caught: torch.Tensor
    eats: torch.Tensor
    energy: torch.Tensor  # with what a caught prey brought
    features: Group


def sense(s: Ints) -> Senses:
    cr, n = s.creature, len(s.third)
    b = torch.arange(n)[:, None]
    who, x, mode = cr[..., eco.WHO], cr[..., eco.X], cr[..., eco.MODE]
    traits = s.traits[b, who]
    trait = lambda name: traits[..., eco.TRAIT[name]]
    there = cr[..., eco.ALIVE] > 0
    caught = there & (mode == eco.CAUGHT)
    alive = there & ~caught
    hunts, flies, size = trait("hunts") > T1 // 2, trait("flies") > T1 // 2, trait("size")
    eats = (
        hunts[:, :, None]
        & ~(hunts | flies)[:, None, :]
        & (PREY * size[:, None, :] + PREY_SLACK < PREDATOR * size[:, :, None])
    )
    _, some, eater = nearest(x, eats.transpose(1, 2) & there[:, None, :])
    eaten = torch.zeros_like(x).scatter_add_(1, eater, (caught & some) * size)
    meal = (eaten * q24(eco.MEAL)) // size.clamp(min=T1 // 100)
    energy = (cr[..., eco.ENERGY] + meal).clamp(max=ONE)
    both = alive[:, :, None] & alive[:, None, :]
    hidden_ = (x < eco.COVER * P1) | (x > (eco.W - eco.COVER) * P1)
    same = (who[:, :, None] == who[:, None, :]) & ~torch.eye(SLOTS, dtype=torch.bool)
    sight = trait("sight") * round(eco.SIGHT) << (PX - TQ)
    found = (
        nearest(x, both & eats.transpose(1, 2) & (energy < q24(eco.PEACE))[:, None, :]),
        nearest(x, both & eats & ~hidden_[:, None, :]),
        nearest(x, both & same),
    )
    near = []
    for gap, some, _ in found:
        d = torch.where(some, gap.abs(), 2 * eco.W * P1)
        # 0.6, 0.7 and 1 of its sight, by 4096ths (sight >> 6 first: 32 bits)
        parts = [((sight >> 6) * k) >> 6 for k in (2458, 2867, 4096)]
        edges = torch.stack([*(d - part for part in parts), d - 60 * P1], -1)
        near += [
            flag(torch.stack([some, torch.sign(gap)], -1)),
            Group.of(d.clamp(max=eco.W * P1)[..., None], 1 / (eco.W * P1), 1), ramp(edges, 20 * P1),
        ]  # fmt: skip
    at = (x // (eco.COLUMN * P1)).clamp(0, eco.COLS - 1)
    here = s.column[b, at]
    beside = torch.stack([(at + k).clamp(0, eco.COLS - 1) for k in (-2, -1, 0, 1, 2)], -1)
    land = under(s.ground[b[..., None], beside], s.glob[:, 3][:, None, None])
    kinds = torch.nn.functional.one_hot(who, eco.SPECIES).bool() & alive[..., None]
    free = ~there
    rank = (torch.cumsum(free.long(), 1) - free.long()).clamp(max=1) * free
    u = s.noise[:, eco.NOISE_GLOBAL + eco.COLS * eco.NOISE_COLUMN :].view(n, SLOTS, -1)
    grown = here[..., eco.GROWTH]
    room = 2 * alive.long().sum(1, keepdim=True) - (2 * (SLOTS - eco.ROOM) - 1)
    a = alive[..., None]
    x20 = [x - 20 * P1, (eco.W - 20) * P1 - x, x - eco.COVER * P1, (eco.W - eco.COVER) * P1 - x]
    f = cat(
        [
            flag(torch.stack([alive, free, rank], -1)), flag((~kinds.any(1))[:, None].expand(-1, SLOTS, -1)), Group.of(traits * a, 1 / T1, 1),
            flag(cr[..., eco.DIR : eco.DIR + 1]), _masked(thermometer(energy), a),
            flag(torch.nn.functional.one_hot(mode.clamp(max=3), 4) * a), Group.of(grown.clamp(max=ONE // 10)[..., None], 10 / ONE, 1), fine(grown),
            Group.of(here[..., eco.KIND : eco.KIND + 1], 1 / 4, 1), Group.of(here[..., eco.SNOW : eco.SNOW + 1], 1 / ONE, 1),
            Group.of((x - at * eco.COLUMN * P1)[..., None], 1 / (eco.COLUMN * P1), 6), _flat(land), ramp(torch.stack(x20, -1), 20 * P1),
            *near, noise(u), ramp(room[:, None].expand(-1, SLOTS, -1), 2),
        ]
    )  # fmt: skip
    return Senses(traits, alive, caught, eats, energy, f)


def _masked(g: Group, a: torch.Tensor) -> Group:
    return Group(g.x * a, g.unit, g.top)


def _flat(g: Group) -> Group:
    k = g.x.shape[-2]
    return Group(g.x.flatten(-2), np.tile(g.unit, k), np.tile(g.top, k))


def kind_reads(s: Ints, growth, health) -> Group:
    f = fine(growth)
    two = Group(f.x[..., 1:], f.unit[1:], f.top[1:])
    root = ramp((growth - q24(eco.ROOT))[..., None], ROOT_RAMP)
    return cat([two, root, fine(health), under(s.ground, s.glob[:, 3:])])


def fate_reads(s: Ints, se: Senses, x, energy, mode) -> Group:
    chased = (
        se.eats.transpose(1, 2) & (se.alive & (mode == eco.HUNT))[:, None, :] & se.alive[:, :, None]
    )
    gap, some, _ = nearest(x, chased)
    d = (torch.where(some, gap.abs(), 2 * eco.W * P1) - round(eco.CATCH) * P1)[..., None]
    ends = torch.stack([x + 60 * P1, (eco.W + 60) * P1 - x], -1)
    u = s.noise[:, eco.NOISE_GLOBAL + eco.COLS * eco.NOISE_COLUMN :].view(-1, SLOTS, eco.NOISE_SLOT)
    return cat(
        [
            thermometer(energy),
            flag(some[..., None]),
            ramp(d, 2 * P1),
            ramp(d, 10 * P1),
            ramp(ends, 10 * P1),
            noise(u),
        ]
    )


# ---- the network


@dataclass
class Params:
    layers: dict[str, Layer]
    reads: dict[
        str, np.ndarray
    ]  # the unit of each layer's inputs, as its weights have it folded in


def _sequence(p: Params, name, layers, x: Group | None, unit_in, outs):
    """Integer layers for one of ecomodel's sequences: from features (x) or hidden units (unit_in) to its outputs' units."""
    for k, layer in enumerate(layers):
        w, b = (
            layer.weight.detach().cpu().double().numpy(),
            layer.bias.detach().cpu().double().numpy(),
        )
        if layer.hidden:
            top = layer.top.cpu().double().numpy()
            unit, reach = np.maximum(top, top.max() / 100) / 255, HIDDEN_U8
        else:
            unit, reach = outs
        if x is not None:
            p.layers[f"{name}{k}"] = _first(w, b, x, unit, reach, wide=layer.wide)
        else:
            p.layers[f"{name}{k}"] = _quant(w, b, unit_in, 255, unit, reach, wide=layer.wide)
        p.reads[f"{name}{k}"] = unit_in if x is None else _feature_units(x)
        x, unit_in = None, unit
    return unit_in


def _feature_units(g: Group) -> np.ndarray:
    return g.unit * 2.0 ** feature_shifts(g)


def _spread(g: Group, sh: Group) -> Group:
    return cat([g, Group(sh.x[:, None].expand(-1, g.x.shape[1], -1), sh.unit, sh.top)])


def _taps(g: Group) -> Group:
    return Group(taps(g.x), np.tile(g.unit, 3), np.tile(g.top, 3))


def taps(x: torch.Tensor) -> torch.Tensor:
    """A column's features beside its neighbours' (0 past the ends)."""
    z = torch.zeros_like(x[:, :1])
    return torch.cat([torch.cat([z, x[:, :-1]], 1), x, torch.cat([x[:, 1:], z], 1)], -1)


# the outputs' units: changes straight at the state's scale, logits at 2**LQ
LOGIT = 2.0**-LQ
CTX = 2.0**-11  # the context, 16 bits


def _context(ctx: torch.Tensor) -> Group:
    return Group.of(ctx, CTX, 16)


def quantize(m: ecomodel.Student, probe: ecomodel.State) -> Params:
    """The trained student's layers in integers; its ranges (Rounded.top) must have been watched in training."""
    assert bool(m.col1.top.any()), "no ranges: train with Config.rounds under 1"
    s, p = Ints.of(probe), Params({}, {})
    n = len(s.third)
    sg = m.scale_glob.cpu().double().numpy()
    change = np.array(
        [1 / (sg[0] * ONE), 1 / (sg[1] * ONE), 1 / (sg[2] * ONE), 1 / (sg[3] * garden.H * P1)]
    )
    com = common(s)
    outs = np.concatenate([change, np.full(ecomodel.CONTEXT, CTX)])
    _sequence(p, "glob", m.glob, cat([com, pooled(s)]), None, (outs, WIDE))
    sh = cat([_context(torch.zeros(n, ecomodel.CONTEXT, dtype=torch.long)), com])
    ci = _taps(_spread(columns(s), sh))
    lin = lambda c: (
        c.weight.detach().cpu().double().numpy().transpose(0, 2, 1).reshape(c.out_channels, -1)
    )
    unit = lambda c: np.maximum(t := c.top.cpu().double().numpy(), t.max() / 100) / 255
    bias = lambda c: c.bias.detach().cpu().double().numpy()
    p.layers["col1"] = _first(lin(m.col1), bias(m.col1), ci, unit(m.col1), HIDDEN_U8)
    p.reads["col1"] = _feature_units(ci)
    p.reads["col2"] = np.tile(unit(m.col1), 3)
    p.layers["col2"] = _quant(
        lin(m.col2), bias(m.col2), np.tile(unit(m.col1), 3), 255, unit(m.col2), HIDDEN_U8
    )
    sc = m.scale_col.cpu().double().numpy()
    _sequence(p, "col_out", [m.col_out], None, unit(m.col2), (1 / (sc * ONE), WIDE))
    zero = torch.zeros(n, eco.COLS, dtype=torch.long)
    reads = cat(
        [
            hidden(torch.zeros(n, eco.COLS, ecomodel.WIDTH, dtype=torch.long), unit(m.col2)),
            kind_reads(s, zero, zero),
        ]
    )
    _sequence(p, "kind", m.col_kind, reads, None, (LOGIT, WIDE))
    se = sense(s)
    body = _sequence(p, "body", m.body, _spread(se.features, sh), None, None)
    # move in px at 2**PX; energy in its kind's hunger at 2**12; bites at Q24
    do = np.array([LOGIT] * 6 + [1 / (eco.RUN * P1), 2.0**-12, 1 / (ecomodel.BITE * ONE)])
    _sequence(p, "do", m.do, None, body, (do, WIDE))
    _sequence(p, "come", m.come, None, body, (LOGIT, WIDE))
    z = torch.zeros(n, SLOTS, dtype=torch.long)
    reads = cat(
        [
            hidden(torch.zeros(n, SLOTS, ecomodel.WIDTH, dtype=torch.long), body),
            fate_reads(s, se, z, z, z),
        ]
    )
    _sequence(p, "fate", m.fate, reads, None, (LOGIT, WIDE))
    return p


def modules(m: ecomodel.Student) -> dict[str, ecomodel.Rounded]:
    """The student's layers by the names of quantize."""
    several = {
        "glob": m.glob,
        "col_out": [m.col_out],
        "kind": m.col_kind,
        "body": m.body,
        "do": m.do,
        "come": m.come,
        "fate": m.fate,
    }
    out = {f"{name}{k}": layer for name, those in several.items() for k, layer in enumerate(those)}
    return {"col1": m.col1, "col2": m.col2, **out}


def align(m: ecomodel.Student, probe: ecomodel.State) -> None:
    """Have the student round its weights as quantize will, once its ranges are held."""
    reads = quantize(m, probe).reads
    for name, layer in modules(m).items():
        its = reads[name][: len(layer.reads)]  # a convolution's taps read the same units
        layer.reads.copy_(torch.as_tensor(its, dtype=layer.reads.dtype))


def _run(p: Params, name: str, x: torch.Tensor) -> torch.Tensor:
    k = 0
    while f"{name}{k}" in p.layers:
        x = p.layers[f"{name}{k}"](x)
        k += 1
    return x


def draw(
    logits: torch.Tensor, current: torch.Tensor, u: torch.Tensor, rare: int = RARE
) -> torch.Tensor:
    """ecomodel.choose, in the log domain."""
    off = torch.full_like(logits, -rare).scatter_(-1, current[..., None], 0)
    return decide(logits + off, u)


def step(p: Params, s: Ints, draws: torch.Tensor) -> Ints:
    """ecomodel.Student.step in integers (draws: 24-bit, B x SLOTS + COLS x 6)."""
    us, uc = draws[:, :SLOTS], draws[:, SLOTS:]
    com = common(s)
    g = _run(p, "glob", cat([com, pooled(s)]).x)
    sh = cat([_context(g[:, 4:].clamp(-I16, I16)), com])
    low = s.ground.max(1).values
    r, wind, warm, water = (s.glob + g[:, :4]).unbind(1)
    glob = torch.stack(
        [
            r.clamp(0, ONE),
            wind.clamp(-2 * ONE, 2 * ONE),
            warm.clamp(0, ONE),
            torch.minimum(torch.maximum(water, low - eco.LAKE_HIGH * P1), low - eco.LAKE_LOW * P1),
        ],
        1,
    )
    # columns
    h = p.layers["col2"](taps(p.layers["col1"](_taps(_spread(columns(s), sh)).x)))
    c, d = s.column, _run(p, "col_out", h)
    grown = lambda name, k: (c[..., k] + d[..., COL[name]]).clamp(0, ONE)
    growth, health = grown("growth", eco.GROWTH), grown("health", eco.HEALTH)
    kind0 = c[..., eco.KIND]
    kind = draw(
        _run(p, "kind", torch.cat([h, kind_reads(s, growth, health).x], -1)), kind0, uc[..., 0]
    )
    new = (kind > 0) & (kind0 == 0)
    sprout = torch.where(
        s.action == garden.ACTIONS.index("SEED"), q24(garden.SEED_GROWTH), q24(eco.SPROUT)
    )[:, None]
    value = lambda old, fresh: torch.where(kind == 0, 0, torch.where(new, fresh, old))
    after = torch.stack(
        [
            grown("moist", eco.MOIST),
            kind,
            value(growth, sprout),
            value(health, ONE),
            grown("snow", eco.SNOW),
        ],
        -1,
    )
    column = torch.where(mine(s)[..., None], after, c)
    # creatures: what they do
    se, cr = sense(s), s.creature
    body = _run(p, "body", _spread(se.features, sh).x)
    do, alive = _run(p, "do", body), se.alive
    mode0 = cr[..., eco.MODE].clamp(max=3)
    mode = draw(do[..., DO["mode"]], mode0, us[..., 0], rare=0)
    left = draw(do[..., DO["turn"]], (cr[..., eco.DIR] < 0).long(), us[..., 1], rare=0) == 1
    heading = torch.where(left, -1, 1)
    # within a screen of the view either way: far past where anything goes, and 32 bits hold it
    x = (cr[..., eco.X] + do[..., DO["move"]]).clamp(-eco.W * P1, 2 * eco.W * P1)
    at = (x // (eco.COLUMN * P1)).clamp(0, eco.COLS - 1)
    there = (torch.gather(column[..., eco.GROWTH], 1, at) - q24(eco.STUB)).clamp(min=0)
    bite = torch.minimum(do[..., DO["bite"]].clamp(0, q24(ecomodel.BITE)), there) * (
        alive & (mode == eco.GRAZE)
    )
    column[..., eco.GROWTH] = column[..., eco.GROWTH].scatter_add(1, at, -bite).clamp(min=0)
    hunger = round(eco.HUNGER * ONE) * (HUNGER_LEAST + se.traits[..., eco.TRAIT["hunger"]]) >> TQ
    spent = round_shift(do[..., DO["spend"]] * hunger, 12)
    energy = (se.energy + spent + ((bite * FEEDS) >> FEEDS_SHIFT)).clamp(0, ONE)
    # what becomes of them
    fate = _run(p, "fate", torch.cat([body, fate_reads(s, se, x, energy, mode).x], -1))
    none = torch.zeros_like(mode)
    event = lambda name, k: alive & (draw(fate[..., FATE[name]], none, us[..., k]) == 1)
    caught = event("caught", 2)
    lives = alive & ~(event("gone", 3) & ~caught)
    parent = event("parent", 4) & lives & ~caught
    who, age = cr[..., eco.WHO].clone(), cr[..., eco.AGE] + 1
    mode = torch.where(caught, eco.CAUGHT, mode)
    free = ~lives & ~se.caught
    i = torch.nonzero(parent.any(1) & (free.sum(1) > eco.ROOM)).flatten()
    a, f = parent.long().argmax(1)[i], free.long().argmax(1)[i]
    born = torch.zeros_like(lives)
    born[i, f] = True
    x[i, f], who[i, f], heading[i, f] = x[i, a], who[i, a], -heading[i, a]
    energy[i, a] -= q24(eco.BIRTH_COSTS)
    energy[i, f] = q24(eco.BORN_WITH)
    come = _run(p, "come", body)
    species = draw(come[..., COME["who"]], none, us[..., 5])
    comes = ~(cr[..., eco.ALIVE] > 0) & ~born & (species > 0)
    side = torch.where(come[..., 6] > come[..., 5], -1, 1)
    inset = torch.where(species - 1 == eco.FLYER, -10, eco.COVER)
    x = torch.where(comes, (eco.W // 2 - side * (eco.W // 2 - inset)) << PX, x)
    who, heading = torch.where(comes, species - 1, who), torch.where(comes, side, heading)
    energy = torch.where(comes, q24(eco.COMES_WITH), energy)
    fresh = born | comes
    lives = lives | fresh
    creature = (
        torch.stack(
            [
                lives.long(),
                who,
                x,
                heading,
                energy,
                torch.where(fresh, 0, age),
                torch.where(fresh, 0, mode),
            ],
            -1,
        )
        * lives[..., None]
    )
    return Ints(
        s.climate, s.traits, s.ground, glob, column, creature, s.turn, s.third, s.action, s.noise
    )


class Student:
    """The integer student where ecomodel.Student stands: the same step, its state passed through floats exactly as written."""

    def __init__(self, p: Params):
        self.p = p

    def step(self, s: ecomodel.State, draws: torch.Tensor) -> ecomodel.State:
        u = torch.floor(draws.cpu().double() * ONE).long()
        return step(self.p, Ints.of(s), u).state(s)
