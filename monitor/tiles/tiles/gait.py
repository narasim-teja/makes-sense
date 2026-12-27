"""How the worlds' animals move on the picture: where each is shown, given where the state has it, step by step of the world.

The state (tiles.ecosystem) moves a creature a little every step, turns it on the spot and changes its mind for one step
alone; an animal does none of that. So the picture keeps a Walker for each slot, a few bytes, and lets it follow: it stands
until its creature is some way off (Skin.lag), sets off gently, walks or runs after it, and stops only where its stride ends
(Skin.stops). It turns only when it sets off the other way, and stands, eats or lies down once the state has meant it for two
steps. What it does is the state's; when and where, to a few px, is an animal's way of doing it. A prey caught is a puff where
it stood, and its hunter leaps there.

Ints only: x and v in 16ths of an art px, a step's change of v at most EASE. A gait's phase is the px come (frame), so feet that
stand stay where they are.
"""

from dataclasses import dataclass, replace

from . import ecosystem as eco
from .landscape import HOP, LANES
from .skins import FRAME_PX, TO_RUN, TO_WALK, Frame, Skin

U = 16  # a px
STAND, EAT, LIE, CROUCH, STRIKE, PUFF, GONE = range(
    7
)  # what a Walker does; CROUCH moving is stalking
EASE = 2 * U  # the most a step changes its speed
# and the fastest it goes, a step: at 14 frames a second over 4 steps, no frame of a gait is passed over
MOST = 6 * U
NUDGE = 2 * U  # the least pace of one that flees or hunts
HURRY_LAG = 4  # px its state is ahead when one that flees or hunts sets off
CONTENT_LAG = 24  # px, for a hunter that has eaten: it lies a while
FAR = 60 * U  # further than this from its state it is put there
ENTERS = (
    18  # px behind the edge of the view's trees where one that comes from outside is first shown
)
SURE = 2  # steps the state must mean a thing before it shows
STALKS = 4  # steps of hunting before the stalk is a run
PUFFS, STRIKES = 3, 2  # steps a catch's puff and its hunter's leap show
BYTES = 6  # a slot: x and v 16 bits each, depth 8, left 1, run 1, act 3, count 3


@dataclass(frozen=True)
class Walker:
    """One slot as the picture has it: x after this step, v how it came there from the last, both in 16ths of a px; depth, the px
    its feet stand in front of the ground line; what it does, and a count (of steps the state has meant something else, or
    to go before a puff or a leap is over)."""

    x: int = 0
    v: int = 0
    depth: int = 0
    left: bool = False
    run: bool = False
    act: int = GONE
    count: int = 0

    def px(self, phase: int) -> int:
        """Where it is `phase` 256ths into the step."""
        return (self.x - self.v + ((self.v * phase) >> 8)) >> 4


@dataclass(frozen=True)
class Beast:
    """What the picture reads of a creature: x in 16ths of an art px."""

    alive: bool
    who: int
    x: int
    left: bool
    sated: bool
    new: bool
    mode: int
    enters: bool  # it has just come from outside the view, on foot


def off(k: int) -> int:
    """The px slot k's places to stop are shifted by, so that no two animals step together."""
    return 5 * k


def station(k: int, x: int, stops: int) -> int:
    """The place slot k may stop at nearest to x."""
    s = stops * U
    return ((x + off(k) * U + s // 2) // s) * s - off(k) * U


def begin(k: int, b: Beast, skin: Skin) -> Walker:
    if not b.alive:
        return Walker()
    if b.who == eco.FLYER:
        return Walker(b.x, 0, 0, b.left, False, STAND)
    x = b.x + (ENTERS * U if b.left else -ENTERS * U) * b.enters
    return Walker(station(k, x, skin.stops), 0, LANES[k % len(LANES)], b.left, False, STAND)


def means(b: Beast) -> int:
    """What a creature's state would have it do where it stands."""
    if b.mode == eco.REST or (b.who == eco.HUNTER and b.mode == eco.GRAZE and b.sated):
        return LIE
    if b.mode == eco.HUNT:
        return CROUCH
    return EAT if b.mode == eco.GRAZE and b.who != eco.HUNTER else STAND


def nearest(beasts, k: int, admits) -> int:
    """The slot nearest to k's creature among those admitted, or -1."""
    best, at = -1, 0
    for j, b in enumerate(beasts):
        if j != k and b.alive and admits(b) and (best < 0 or abs(b.x - beasts[k].x) < at):
            best, at = j, abs(b.x - beasts[k].x)
    return best


def step(cast: list[Walker], beasts: list[Beast], skins: tuple[Skin, ...]) -> list[Walker]:
    """The Walkers after a step of the world, from those before it and the state it left."""
    out = list(cast)
    struck = set()
    for k, b in enumerate(beasts):
        w = cast[k]
        if b.alive and b.mode == eco.CAUGHT and w.act < PUFF:
            out[k] = replace(w, v=0, act=PUFF, count=PUFFS)
            h = nearest(beasts, k, lambda o: o.who == eco.HUNTER and o.mode == eco.HUNT)
            if h >= 0 and cast[h].act < PUFF:
                to = w.x + (6 * U if cast[h].x > w.x else -6 * U)
                out[h] = Walker(to, to - cast[h].x, w.depth, cast[h].x > w.x, False, STRIKE, STRIKES)  # fmt: skip
                struck.add(h)
            struck.add(k)
    for k, b in enumerate(beasts):
        if k not in struck:
            out[k] = follow(k, cast[k], b, skins[b.who], beasts, cast)
    return out


def follow(k: int, w: Walker, b: Beast, skin: Skin, beasts, cast) -> Walker:
    if w.act == PUFF and w.count > 1:
        return replace(w, count=w.count - 1)
    if not b.alive or w.act >= PUFF or b.new or abs(b.x - w.x) > FAR:
        return begin(k, b, skin)
    if b.who == eco.FLYER:
        return Walker(b.x, b.x - w.x, 0, b.left, False, STAND)
    if w.act == STRIKE:
        act = STRIKE if w.count > 1 else LIE if b.sated else STAND
        return replace(w, v=0, act=act, count=max(0, w.count - 1))
    gap = b.x - w.x
    hurried = b.mode in (eco.FLEE, eco.HUNT)
    if w.v == 0:
        meant = means(b)
        count = w.count + 1 if meant != w.act else 0
        lag = CONTENT_LAG if w.act == LIE else HURRY_LAG if hurried else skin.lag
        if abs(gap) < lag * U:
            return replace(w, act=meant, count=0) if count >= SURE else replace(w, count=count)
        w = replace(w, left=gap < 0, act=STAND, count=0, run=False)
    side = -1 if w.left else 1
    speed, ahead = abs(w.v), gap * side
    count = min(w.count + 1, STALKS) if hurried else 0
    hunts = b.mode == eco.HUNT
    sure = count >= (STALKS if hunts else SURE)
    least = NUDGE if hurried else skin.pace * U
    want = max(speed - EASE, min(speed + EASE, max(least, min(ahead // 2, MOST))))
    # to the place to stop nearest to its creature, or to the next one ahead that it can stop at gently
    most = 0 if speed <= max(skin.pace * U, EASE) else speed - EASE
    left = (station(k, b.x, skin.stops) - w.x) * side
    if left < most:
        left = -((w.x + off(k) * U) * side) % (skin.stops * U)
        if left < most:
            left += skin.stops * U
    v = min(want, left)
    if v == 0:
        return replace(w, v=0, run=False, act=STAND, count=0)
    run = sure or v > skin.pace * U + U + U // 2 or (w.run and v > skin.pace * U)
    now = ((w.x >> 4) + off(k)) * side % (FRAME_PX * len(skin.walk))
    if now not in (TO_WALK if w.run else TO_RUN):
        run = w.run
    act = CROUCH if hunts and count >= SURE else STAND
    depth = w.depth
    if hunts:
        prey = nearest(beasts, k, lambda o: o.who in (eco.SMALL, eco.LARGE))
        if prey >= 0 and cast[prey].act < PUFF:
            depth += (cast[prey].depth > depth) - (cast[prey].depth < depth)
    return Walker(w.x + v * side, v * side, depth, w.left, run, act, count)


# ---- what is seen of it

CHEWS, LOOKS = 12, 16  # of every LOOKS steps an animal eats for CHEWS, then looks up
BEATS, GLIDES = 2, 3  # of every GLIDES wingbeats' way a flyer beats for BEATS, and glides


def frame(k: int, w: Walker, skin: Skin, phase: int, t: int) -> Frame:
    """The pose of slot k's animal in this frame, and how high it is off the ground."""
    if w.act == STRIKE:
        return Frame(skin.leap, HOP[(phase >> 5) & 7] if w.v else 0)
    if w.v:
        gait = skin.run if w.run else skin.stalk if w.act == CROUCH else skin.walk
        return gait[stride(k, w, phase) // FRAME_PX % len(gait)]
    if w.act == EAT:
        beat = (t + 5 * k) % LOOKS
        return Frame(skin.eats[beat & 1] if beat < CHEWS else skin.stands)
    return Frame({LIE: skin.lies, CROUCH: skin.crouches}.get(w.act, skin.stands))


def stride(k: int, w: Walker, phase: int) -> int:
    """The px of its way it has come, from where its gait begins."""
    come = w.px(phase) + off(k)
    return -come if w.left else come


def wings(k: int, w: Walker, skin: Skin, phase: int) -> Frame:
    """A flyer's: some beats, then a glide."""
    way = stride(k, w, phase)
    n = len(skin.walk)
    if way // (FRAME_PX * n) % GLIDES >= BEATS:
        return skin.walk[1]
    return skin.walk[way // FRAME_PX % n]
