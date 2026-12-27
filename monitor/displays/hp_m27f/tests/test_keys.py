"""The stub's keys routine (hp_m27f.stub.keys_source) on the emulator, around the firmware's own key poll."""

import pytest
from aeon.emulate import Machine
from mt9700 import riu

from hp_m27f import buttons, firmware, mailbox, patch, stub
from hp_m27f.image import DUMP, LOAD_OFFSET

RETURN = 0x7FFFF0  # a return address no code holds
RIU_POINTER = (
    0xB0001208  # where the firmware keeps the RIU's base (its accessors add twice the register)
)
STACK = 0xB000BF00
SAR = {1: 0x3A22, 2: 0x3A24}  # the ADC channels the poll reads
IDLE = 0x3FF  # 10 bits at rest; pressed: ~0x11D or 0 (measured); the poll reads them >> 2


@pytest.fixture(scope="module")
def image():
    if not DUMP.exists():
        pytest.skip("no firmware dump")
    return patch.patched(DUMP.read_bytes())


def poll(image, ch1, ch2, keys_word, tick_word):
    """Run the keys routine as a call site would: what it answers, and the byte it kept."""
    ram = {}
    # the firmware's RIU base, which its register accessors read from RAM, then the words the routine reads
    for addr, word in (
        (RIU_POINTER, riu.RIU_BASE),
        (stub.KEYS_AT, keys_word),
        (mailbox.FAR_TICK, tick_word),
    ):
        ram.update({addr + i: (word >> 8 * i) & 0xFF for i in range(4)})
    regs = {riu.bus_address(SAR[1]): ch1, riu.bus_address(SAR[2]): ch2}

    def load(a, w):
        if a >= 0xB0000000 and a < 0xB0010000:
            return int.from_bytes(bytes(ram.get(a + i, 0) for i in range(w)), "little")
        if a >= riu.RIU_BASE:
            base = a & ~1
            v = regs.get(base, 0)
            return (v >> 8 * (a - base)) & ((1 << 8 * w) - 1) if w < 2 else v
        return int.from_bytes(image[a + LOAD_OFFSET : a + LOAD_OFFSET + w], "little")

    def store(a, w, x):
        if 0xB0000000 <= a < 0xB0010000:
            ram.update({a + i: (x >> 8 * i) & 0xFF for i in range(w)})

    m = Machine(lambda pc: image[pc + LOAD_OFFSET : pc + LOAD_OFFSET + 4], load, store)
    m.regs[1], m.regs[9] = STACK, RETURN
    m.run(stub.KEYS_ROUTINE, until=lambda pc: pc == RETURN, limit=200_000)
    return m.regs[3] & 0xFF, ram.get(stub.KEYS_AT + 4)


TICKING = mailbox.TICK_MAGIC | 4


@pytest.mark.parametrize(
    "ch1,ch2,bit", [(0x11D, IDLE, 1), (0, IDLE, 3), (IDLE, 0x11D, 2), (IDLE, 0, 4)]
)
def test_each_button_reaches_the_firmware_unless_the_world_has_them(image, ch1, ch2, bit):
    got, kept = poll(image, ch1, ch2, 0, TICKING)
    assert not got & (1 << bit) and kept == got  # out of world mode: the firmware sees the press
    got, kept = poll(image, ch1, ch2, stub.KEYS_MAGIC, TICKING)
    assert (
        got & firmware.KEY_BUTTONS == firmware.KEY_BUTTONS
    )  # world mode: released for the firmware
    assert not kept & (1 << bit)  # but kept for the program
    got, _ = poll(image, ch1, ch2, stub.KEYS_MAGIC, 0)
    assert not got & (
        1 << bit
    )  # the far tick stopped: the firmware has its buttons whatever RAM holds


def test_the_buttons_are_the_ones_the_stub_hides():
    assert sum(buttons.KEY_BITS) == firmware.KEY_BUTTONS
