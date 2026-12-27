"""What the patch needs to know of HP's firmware: the calls it changes, and the words it reads.

Every address is where the CPU sees it (hp_m27f.image). `tests/test_patch.py` checks each fact here on the dump.
"""

# the sha256 of the firmware's image (image.LOAD_OFFSET to image.image_end) in the dump this was written against
FIRMWARE = "c5c509dd53d91af22f906ce5cf4cc027227324b5cbb8157a7230b109cbb43166"

TARGET = 0x13097  # the power state machine; the main loop calls it every pass
HOOKS = {  # every call of TARGET (address -> what the dump holds there)
    0x2329F: bytes.fromhex("e7fdfbf0"),  # the loop head
    0x23382: bytes.fromhex("e7fdfa2a"),  # the second call, before the loop's inner back edges
}
# The key poll answers an active-low byte: the monitor's buttons 1-4 on bits 1, 3, 2 and 4 (bit 0 a power flag). These five
# calls are all its callers.
KEY_POLL = 0x41433
KEY_HOOKS = {  # every call of KEY_POLL (address -> what the dump holds there)
    0x12AFB: bytes.fromhex("e405d270"),
    0x12E77: bytes.fromhex("e405cb78"),
    0x12F7F: bytes.fromhex("e405c968"),
    0x4154F: bytes.fromhex("e7fffdc8"),
    0x4190C: bytes.fromhex("e7fff64e"),
}
KEY_BUTTONS = 0x1E  # bits 1-4
# The firmware writes glyph slots below 0x400 when it draws text or loads a menu's font. Every one of its 35 port selections
# resolves to a constant (hp_m27f.access). Three select the font port (3), each with this call of its masked register write
# (FONT_SELECT): load_font 0x34455, draw_text 0x35567 and 0x424E6 (called from 0x2DF49). Two more select ports 4 and 14 in
# osd_init (0x35FA1, at boot), each a command that clears OSD memory and waits for it.
FONT_SELECT = 0x4192
FONT_HOOKS = {  # those selections (address -> what the dump holds there)
    0x344C9: bytes.fromhex("e7f9f992"),  # load_font: port 3
    0x355EC: bytes.fromhex("e7f9d74c"),  # draw_text: port 3
    0x4253E: bytes.fromhex("e7f838a8"),  # 0x424E6: port 3
    0xFF55: bytes.fromhex("e7fe847a"),  # osd_init's clear: port 4
    0xFF9B: bytes.fromhex("e7fe83ee"),  # osd_init's clear: port 14
}
MS_COUNTER = 0xB0001218  # its millisecond count, kept by its tick callback 0x47E7B
TICK_PERIOD = (
    345_000  # the tick timer's period as it sets it (aeon.spr.TIMER_MODE): the CPU's cycles in 1 ms
)
CLOCK_GLOBAL = (
    0xB0000B9C  # its CPU clock in Hz; it sets the timer's period to clock / 1000 (0x47F88)
)
