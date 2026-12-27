"""Starting and driving the worlds on a monitor that holds them: the steps of each request, for `serdb run`.

Nothing here touches a monitor. The functions give register steps (hp_m27f.serdb); tiles/c/program.c answers them through the stub's
EXEC command and says what each does. Nothing starts by itself: a monitor just switched on is as it was, until `start`."""

from tiles import ecosystem
from tiles.chip import plan, program

from . import far, mailbox
from .serdb import Step

LANDS = tuple(ecosystem.BIOMES)


def ask(op: str, argument: int = 0) -> list[Step]:
    """One of the worlds' requests (program.OPS)."""
    if not 0 <= argument < 1 << 24:
        raise ValueError("an argument has 24 bits")
    return mailbox.far(far.REQUESTS["ECO"], program.OPS[op] | argument << 8)


def said(a: mailbox.Answer) -> str:
    """An answer in words. The program answers REFUSED for a request that needs what is not there."""
    if not a.done:
        return "not answered"
    if a.cycles == program.REFUSED:
        return "refused: the monitor has no world yet (start one), or no such land or picture"
    return f"cycles {a.cycles}  sum {a.sum:#x}"


def about() -> list[Step]:
    """What image the monitor holds: its length (cycles) and its CRC-32 (sum), as `patch` prints them."""
    return mailbox.far(far.REQUESTS["ABOUT"])


def start(land: str = LANDS[0]) -> list[Step]:
    """A world in this land, shown and running: the far tick is started last, once there is something for it to do."""
    begin = ask("START", LANDS.index(land))
    return [*begin, *ask("SHOW", 1), *ask("RUN", 1), *mailbox.tick(0)]


def stop() -> list[Step]:
    """The monitor as it was: the burn-in byte and the buttons given back, the display too, the far tick off."""
    return [*ask("WORLD", 0), *ask("SHOW", 0), *ask("RUN", 0), *mailbox.tick(None)]


def run(on: bool) -> list[Step]:
    """Let the world go on, or hold it still."""
    return ask("RUN", int(on))


def show(on: bool) -> list[Step]:
    """Show it, or give the display back; the world goes on either way."""
    return ask("SHOW", int(on))


def world_mode(on: bool) -> list[Step]:
    """World mode: the buttons press on the world and the panel stays lit with no source (hp_m27f.buttons)."""
    return ask("WORLD", int(on))


def new(seed: int) -> list[Step]:
    """A new world from this seed, in the next land in turn."""
    return ask("NEW", seed)


def year(minutes: int) -> list[Step]:
    """How long a year lasts (0: program.YEAR_MINUTES again); it answers the ms from a step to the next, and the minutes."""
    if not 0 <= minutes <= program.YEAR_MOST:
        raise ValueError(f"a year lasts at most {program.YEAR_MOST} minutes")
    return ask("YEAR", minutes)


def read(*names: str) -> list[Step]:
    """Words of the report (plan.REPORT), each in its answer's cycles."""
    return [s for name in names for s in ask("READ", plan.REPORT.index(name))]
