"""Register access: the RIU base, and which routines write the OSD banks."""

from aeon.values import propagate
from mt9700 import riu

from hp_m27f import access, osd


def test_riu_base_is_set_to_0xa0000000(image):
    store = image.program.at(0x47C2D)
    regs = dict(next(r for i, r in propagate(image.program.body(0x47C19)) if i is store))
    assert store.text == f"bg.sw {access.RIU_BASE_POINTER & 0xFFFF}(r10), r7"
    assert regs[10].value + (access.RIU_BASE_POINTER & 0xFFFF) == access.RIU_BASE_POINTER
    assert regs[7].value == riu.RIU_BASE


def test_osd_banks_are_written_by_the_osd_routines(image):
    osd_writers = {
        a.function for a in access.accesses(image.program) if riu.bank(a.reg) in (0x101C, 0x101D)
    }
    named = {r.entry for r in osd.ROUTINES}
    assert {0x34455, 0x3544C, 0x35567, 0x40110, 0x35B4B} <= osd_writers & named
