"""The form machinery: one pattern drives decode, encode, print and parse, and
a table that could read one word two ways refuses to build."""

import pytest

from aeon.encoding import AsmError, Form, FormTable, Imm, Reg, Target, bits, overlap, sext
from aeon.isa import width_for_first_byte

D, A = Reg(writes=True), Reg()


def test_field_helpers():
    assert bits(0xABCD, 15, 12) == 0xA
    assert bits(0xABCD, 3, 0) == 0xD
    assert sext(0x1F, 5) == -1
    assert sext(0x0F, 5) == 15
    assert sext(0xFFF0, 16) == -16


def test_one_pattern_drives_all_four_directions():
    f = Form("x.ld", "100010 DDDDD oooo 0", "{D}, {o}", {"D": D, "o": Imm(True, 2)})
    word = 0b100010_00011_1111_0  # r3, offset field -1 -> -2 bytes
    values = f.decode(word, 0)
    assert values == {"D": 3, "o": -2}
    assert f.format(values) == "r3, -2"
    assert f.parse(" r3 ,-2 ", {}) == values
    assert f.encode(values, 0) == word


def test_operand_bits_need_not_be_contiguous():
    f = Form("x.split", "100010 aa 000 aaa 00", "{a}", {"a": Imm(False)})
    assert f.decode(0b100010_10_000_011_00, 0) == {"a": 0b10011}
    assert f.encode({"a": 0b10011}, 0) == 0b100010_10_000_011_00


def test_target_is_bytes_from_the_instruction_itself():
    f = Form("x.j", "100100 tttttttttt", "{t}", {"t": Target()})
    assert f.decode(0b100100_1111111101, 0x1000) == {"t": 0x1000 - 3}
    assert f.encode({"t": 0x1003}, 0x1000) & 0x3FF == 3  # odd displacements are legal
    with pytest.raises(AsmError):
        f.encode({"t": 0x1000 + 512}, 0x1000)  # 10 signed bits reach -512..511


def test_ranges_and_scales_are_enforced_not_truncated():
    f = Form("x.i", "100110 DDDDD sssss", "{D}, {s}", {"D": D, "s": Imm(True, 4)})
    assert f.encode({"D": 1, "s": -64}, 0) & 0x1F == 0b10000
    for bad in (64, -68, 6):  # past +60, past -64, not a multiple of 4
        with pytest.raises(AsmError):
            f.encode({"D": 1, "s": bad}, 0)


def test_form_rejects_a_template_that_drops_a_field():
    with pytest.raises(ValueError):
        Form("x.bad", "100010 DDDDD AAAAA", "{D}", {"D": D, "A": A})


def test_nonzero_register_makes_two_forms_disjoint():
    load = Form(
        "x.lb",
        "000100 DDDDD AAAAA oooooooo",
        "{D}, {o}({A})",
        {"D": Reg(True, True), "A": A, "o": Imm(True)},
    )
    pc = Form("x.pc", "000100 00000 AAAAA oooooooo", "{o}({A})", {"A": A, "o": Imm(True)})
    assert not overlap(load, pc)
    word = 0b000100_00000_00001_00000100  # rD = 0
    assert load.decode(word, 0) is None
    assert pc.decode(word, 0) == {"A": 1, "o": 4}
    with pytest.raises(AsmError):
        load.encode({"D": 0, "A": 1, "o": 0}, 0)


def test_table_refuses_overlapping_forms():
    a = Form("x.a", "100010 DDDDD AAAAA", "{D}, {A}", {"D": D, "A": A})
    b = Form("x.b", "100010 00000 AAAAA", "{A}", {"A": A})
    with pytest.raises(ValueError, match="match the same words"):
        FormTable([a, b], width_for_first_byte)


def test_table_refuses_a_width_its_first_byte_contradicts():
    wrong = Form("x.w", "000010 DDDDD AAAAA", "{D}, {A}", {"D": D, "A": A})  # 0xx is 24-bit
    with pytest.raises(ValueError, match="width"):
        FormTable([wrong], width_for_first_byte)
