"""The special registers a program on the AEON reads or writes, by their OpenRISC numbers (bg.mfspr, bg.mtspr)."""

from pathlib import Path

INCLUDE = Path(__file__).resolve().parents[1] / "c"  # cpu.h, which reads these in C

SR = 0x11  # the supervision register
SR_INTERRUPTS = 0x06  # its two enable bits: external interrupts and the tick timer's
TIMER_MODE = 0x5000  # the tick timer's mode (TTMR): bits 27:0 are its period
TICK_COUNT = 0x5001  # its count (TTCR), in CPU cycles


def defines() -> dict[str, int]:
    """The names cpu/aeon/c/cpu.h reads them by, for a program's chip.h."""
    return {
        "SPR_SR": SR,
        "SR_INTERRUPTS": SR_INTERRUPTS,
        "SPR_TIMER_MODE": TIMER_MODE,
        "SPR_TICK_COUNT": TICK_COUNT,
    }
