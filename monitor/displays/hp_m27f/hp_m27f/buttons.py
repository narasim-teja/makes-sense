"""What the M27f gives the worlds' buttons and world mode (tiles.chip.buttons is the rule): its keys' bits, and the flag that keeps
its panel lit with no source.

Setting the firmware's burn-in flag is what its own burn-in entry (0x39F9F) does: the no-signal countdown is then never armed. The
byte is saved first and written back after."""

from . import stub

BURN_IN_AT, BURN_IN_BIT = 0xB0002684, 0x10
LOST_MS = 3000  # no source seen this long: gone (the frame edge bit is set ~3% of the time while one sends)
BURN_IN_HELD = 0xB1B1  # the top half of the world's word while it holds the saved byte

# buttons 1-4 in the byte the firmware's key poll answers
KEY_BITS = (1 << 1, 1 << 3, 1 << 2, 1 << 4)


def defines() -> dict[str, int]:
    """What chip.h holds of these."""
    return {
        "BURN_IN_AT": BURN_IN_AT,
        "BURN_IN_BIT": BURN_IN_BIT,
        "BURN_IN_HELD": BURN_IN_HELD,
        "KEYS_MAGIC": stub.KEYS_MAGIC,
        "LOST_MS": LOST_MS,
        **{f"KEY{k}": b for k, b in enumerate(KEY_BITS)},
    }
