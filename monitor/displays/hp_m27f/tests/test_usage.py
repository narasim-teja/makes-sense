"""What the firmware leaves unused: windows and font slots."""

import pytest
from aeon.memory import accesses
from mt9700 import osd as engine
from tiles import canvas

from hp_m27f import access, display, osd, usage


@pytest.fixture(scope="module")
def windows(image):
    return usage.windows(image.program)


@pytest.fixture(scope="module")
def loads(image):
    return usage.font_loads(image.program)


def test_no_call_shows_or_draws_into_windows_0_and_5_and_only_5_is_unused(windows):
    ws, _ = windows
    assert [w.index for w in ws if not (w.shown or w.drawn_into)] == [0, 5]
    assert [w.index for w in ws if w.unused] == [5]  # 0 holds the no-signal box (usage.SEEN)
    assert osd.FIRMWARE_WINDOWS == tuple(w.index for w in ws if not w.unused)
    assert {w.index for w in ws if w.shown} == {1, 2, 3, 4, 6, 7}
    assert ws[5].cell_bases == set()  # never even configured
    assert ws[0].cell_bases == {0}  # cells 0x000 .. before window 1's first cell
    assert min(b for w in ws[1:] for b in w.cell_bases) == 0x3D  # where window 1 starts


def test_the_unresolved_window_calls_only_hide_or_restore(windows):
    _, unresolved = windows
    assert unresolved
    assert all(u.what in ("set_window_enable(None, 0)", "current window = ?") for u in unresolved)


def test_window_enable_is_bit_0_of_the_block(image):
    (write,) = access.accesses_in(image.program, usage.SET_WINDOW_ENABLE, {3: 5, 4: 1})
    offset, bit = engine.SHOWN
    assert (write.reg, write.value, write.mask) == (engine.window_register(5, offset), 1, bit)


def test_font_ram_below_0x400_is_all_per_page_scratch(image, loads):
    resolved, unresolved = loads
    assert len(resolved) == 104 and len(unresolved) == 1
    runs = usage.never_loaded(resolved)
    assert [(r.start, r.stop) for r in runs] == [(0x000, 0x002), (0x150, 0x1F8)]
    starts, _ = usage.text_slot_starts(image.program)
    assert starts == {0x01, 0xA0, 0xC0, 0x131, 0x1A0}  # text fills up from these
    assert max(k for load in resolved for k in load.slots) == 0x3FF


def test_window_5s_cells_lie_over_slots_no_font_load_writes(windows, loads):
    # cells and glyphs are one memory (mt9700.osd.slots_under): the canvas's 600 cells sit over a run of slots the
    # firmware never loads, and past the first cell of every window of the firmware's
    under = engine.slots_under(display.CELL_BASE, canvas.CELLS)
    assert any(
        r.start <= under.start and under.stop <= r.stop for r in usage.never_loaded(loads[0])
    )
    ws, _ = windows
    assert max(b for w in ws for b in w.cell_bases) < display.CELL_BASE


def test_the_firmware_never_addresses_font_ram_above_slot_0x3ff(image, loads):
    resolved, _ = loads
    assert all(load.slot + load.units <= usage.CODES for load in resolved)
    bank = [a for a in accesses(image.program.instructions) if a.store and a.address == 0xB00014E0]
    assert bank == []  # the font-bank global keeps its zero


def test_a_multi_slot_glyph_is_addressed_by_its_first_slot(image, loads):
    # Font RAM is per page, so a code is only comparable with sets that are
    # 2 bpp on every page: [0x326, 0x3A0) (all 2-bpp boundaries are at most
    # 0x326, all 3-bpp boundaries at least 0x3A0).
    resolved, _ = loads
    assert all(load.slot % 2 == 0 for load in resolved if load.bpp == 2)
    codes = {s.arg(2) for s in image.program.call_sites[0x3544C] if s.arg(2) is not None}
    always_2bpp = sorted(c for c in codes if 0x326 <= c < 0x3A0)
    assert always_2bpp and all(c % 2 == 0 for c in always_2bpp)
    # The two 2-bpp sets load_menu_fonts loads (at 0x2A2 and 0x39A): all 36
    # constant codes drawn inside them are even (2**-36 by chance).
    in_menu_sets = [c for c in codes if 0x2A2 <= c < 0x30E or 0x39A <= c < 0x3E0]
    assert len(in_menu_sets) == 36 and all(c % 2 == 0 for c in in_menu_sets)


def test_1bpp_loads_sit_below_the_2bpp_boundary(image, loads):
    resolved, _ = loads
    for f in (0x34CD5, 0x3501A):  # the functions that set one boundary value
        (boundary,) = {s.arg(0) for s in image.program.call_sites[0x34CC5] if s.caller == f}
        mine = [load for load in resolved if image.program.function_of(load.at) == f]
        assert all(load.slot < boundary for load in mine if load.bpp == 1)
        assert all(load.slot >= boundary for load in mine if load.bpp == 2)
