"""Register addressing."""

from mt9700 import riu


def test_register_pairs_share_a_32_bit_slot():
    assert riu.bus_address(0x101C66) == 0xA0000000 + 2 * 0x101C66
    assert riu.bus_address(0x101C67) == riu.bus_address(0x101C66) + 1
    assert riu.bus_address(0x101C68) == riu.bus_address(0x101C66) + 4


def test_subbank_bits():
    assert riu.subbank(0x06902F40) == 6
    assert riu.subbank(0x101C66) is None
    assert riu.bus_address(0x06902F40) == riu.bus_address(0x102F40)
    assert riu.bank(0x06902F40) == 0x102F
