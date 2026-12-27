"""Assembler behaviour: labels, ranges, errors that name their line."""

import pytest

from aeon import AsmError, assemble, decode, decode_region, encode


def test_branch_over_one_24_bit_instruction():
    # A 3-byte body makes the backward displacement odd, which is legal: AEON
    # instructions are byte-aligned and displacements count bytes.
    code = assemble("loop:\n  bn.addi r3, r3, 1\n  bt.j loop", base=0x1000)
    out = list(decode_region(code, 0, base=0x1000))
    assert out[1].text == "bt.j 0x1000"
    assert code[3:] == (0x24 << 10 | (-3 & 0x3FF)).to_bytes(2, "big")


def test_forward_label_and_several_labels_on_one_line():
    code = assemble("bn.j end\na: b: bt.nop 0\nend: bt.nop 0")
    assert decode(code, 0).targets == (5,)


def test_out_of_range_operands_raise():
    for mnemonic, operands in [
        ("bt.movi", "r1, 100"),  # simm5: -16..15
        ("bn.sw", "7(r1), r2"),  # word offset must be a multiple of 4
        ("bt.mov", "r40, r1"),  # no such register
        ("bn.lbz", "r0, 0(r1)"),  # that encoding is bn.pclwz
        ("bt.j", "0x400"),  # 10-bit displacement from address 0
    ]:
        with pytest.raises(AsmError):
            encode(mnemonic, operands)


def test_malformed_operands_raise():
    with pytest.raises(AsmError, match="expected operands"):
        encode("bn.lwz", "r3, r1")
    with pytest.raises(AsmError, match="unsupported mnemonic"):
        encode("bn.nosuch", "")


def test_errors_name_their_line():
    with pytest.raises(AsmError, match="line 3"):
        assemble("bt.nop 0\nbt.nop 0\nbt.j nowhere")


def test_duplicate_label_raises():
    with pytest.raises(AsmError, match="defined twice"):
        assemble("x: bt.nop 0\nx: bt.nop 0")


def test_comments_are_ignored():
    assert assemble("bt.jr r9 ; return\n# whole line") == bytes.fromhex("8529")
