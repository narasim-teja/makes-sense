"""The OSD draw path: put_char, the font loads, text and palettes."""

from mt9700 import osd as engine

from hp_m27f import Image, access, osd


def port_selects(image: Image, entry: int) -> list[int]:
    return [
        a.value
        for a in access.accesses(image.program)
        if a.function == entry and a.reg == engine.PORT_SELECT
    ]


def test_put_char_writes_address_attribute_address_code(image):
    seq = port_selects(image, 0x3544C)
    assert seq == [engine.PORT_ADDRESS, engine.PORT_ATTR, engine.PORT_ADDRESS, engine.PORT_CODE]


def test_load_font_selects_the_font_port(image):
    assert engine.PORT_FONT in port_selects(image, 0x34455)


def test_every_font_load_is_whole_12x18_cells(image):
    sites = image.program.call_sites[0x34455]
    assert len(sites) == 83  # 31 jal + 52 tail calls
    for s in sites:
        assert s.arg(2) % engine.cell_bytes(osd.bpp_of_mode(s.arg(3))) == 0, hex(s.ins.addr)
    # One source is not one constant: two paths with their own font join at
    # 0x346E3 and share the tail call.
    assert [s.ins.addr for s in sites if s.arg(1) is None] == [0x346EE]


def test_font_dispatcher_prints_the_load_messages(image):
    printed = {
        image.cstring(s.arg(0))
        for s in image.program.call_sites[0x229A9]
        if s.caller == 0x34DC5 and s.arg(0) is not None
    }
    assert printed == {
        b"<<<LOAD_MENU_ES80_FACTORYPAGE>>>",
        b"<<<LOAD_MENU_MAINKEYLABEL FONT>>>",
        b"<<<LOAD_POWERONLOGOFONT>>>",
    }


def test_draw_text_rasterises_then_places_cells(image):
    callees = [s.ins.targets[0] for s in image.program.calls_in(0x35567)]
    assert 0x41BA0 in callees and 0x3544C in callees
    assert callees.index(0x41BA0) < callees.index(0x3544C)


def test_proportional_font_draws_letters(image):
    h = osd.glyph(image, ord("H"))
    art = ["".join("#" if p else "." for p in row) for row in h.rows]
    assert art[3:15] == [".##......##."] * 5 + [".##########."] * 2 + [".##......##."] * 5
    assert h.advance == 11  # trims 1 and 1


def test_palettes_are_rgb_ui_colours(image):
    colours = osd.palette(image, 0x8E340, 16)
    assert (0xFF, 0xFF, 0xFF) in colours and (0xFF, 0x00, 0x00) in colours
    assert colours[0] == (0x20, 0x22, 0x24)
