"""The monitor's buttons and world mode: the rule tiles/c/program.c follows (a display's tests hold the two equal).

World mode is the worlds having the monitor to themselves. The buttons press on the world, and the panel stays lit with no
source: once the display says none is there, it is told to hold the panel. It lets go the moment a source is seen, and after
LIMIT_MS without one, when the monitor goes to sleep as it would have.

Buttons 1-4 (left to right) press RAIN, SUN, SEED and CALL for PRESS_STEPS world steps. The monitor's own menu is still there: hold
button MENU_KEY for LONG_MS and world mode ends. Hold the two CHORD buttons together for LONG_MS and it starts."""

from dataclasses import dataclass, field

LIMIT_MS = 2 * 3600 * 1000  # with no source this long, sleep

PRESS_STEPS = 20  # in training a press lasts 1 to 40
LONG_MS = 2000
MENU_KEY = 0
CHORD = (1, 2)
CHORD_MS = 200  # a chord button waits this long for the other before the firmware sees it
NEW_KEY = 2  # SEED: held alone for LONG_MS in world mode, a new world


@dataclass
class Buttons:
    """A tick at a time: the ms count and the buttons down (bit k: button k) in; whether the firmware sees every button
    released, and the action a press gave this tick (0: none), out.

    In world mode the firmware sees none: a press of button k shorter than LONG_MS gives action k + 1, and MENU_KEY held LONG_MS
    ends world mode while it is still down, so the firmware sees it and opens its menu. Out of world mode the firmware sees them,
    but a CHORD button pressed when no other is down is held back CHORD_MS waiting for the other; once both are down the chord
    is held back until both are up, and held LONG_MS it starts world mode.

    In world mode NEW_KEY held alone for LONG_MS asks for a new world (new, for that tick), once a hold and while it is still
    down; its release is then no press, as after any hold that long. It is no such hold if another button came down with it or
    during it, or if world mode began while it was down (the chord holds NEW_KEY too)."""

    world: bool = False
    down: int = 0
    since: list = field(default_factory=lambda: [0] * 4)
    chord_since: int = 0  # the ms both CHORD buttons have been down from
    waiting_since: int = 0  # the ms a CHORD button went down with no other down
    waiting: bool = False  # held back from the firmware
    formed: bool = False  # both came down while held back
    holding: bool = False  # NEW_KEY went down in world mode and has been down alone since
    new: bool = False  # this tick asks for a new world

    def tick(self, ms: int, down: int) -> tuple[bool, int]:
        chord = sum(1 << k for k in CHORD)
        action = 0
        for k in range(4):
            b = 1 << k
            if down & b and not self.down & b:
                self.since[k] = ms
            if self.world and self.down & b and not down & b and ms - self.since[k] < LONG_MS:
                action = k + 1
        if self.world and down & 1 << MENU_KEY and ms - self.since[MENU_KEY] >= LONG_MS:
            self.world = False
        self._hold(ms, down)
        held = down & chord
        if not held:
            self.waiting = self.formed = False
        elif not self.down & chord:
            self.waiting, self.waiting_since = True, ms
        if self.waiting and held == chord:
            self.formed = True
        if self.waiting and not self.formed and ms - self.waiting_since >= CHORD_MS:
            self.waiting = False
        if held != chord:
            self.chord_since = ms
        elif not self.world and ms - self.chord_since >= LONG_MS:
            self.world = True
        self.down = down
        return self.world or self.waiting, action

    def _hold(self, ms: int, down: int) -> None:
        key = 1 << NEW_KEY
        if not self.world or down != key:
            self.holding = False
        elif not self.down & key:
            self.holding = True
        self.new = self.holding and ms - self.since[NEW_KEY] >= LONG_MS
        if self.new:
            self.holding = False


def defines() -> dict[str, int]:
    """What chip.h holds of these."""
    return {
        "LIMIT_MS": LIMIT_MS,
        "PRESS_STEPS": PRESS_STEPS,
        "LONG_MS": LONG_MS,
        "MENU_KEY": MENU_KEY,
        "NEW_KEY": NEW_KEY,
        "CHORD": sum(1 << k for k in CHORD),
        "CHORD_MS": CHORD_MS,
    }
