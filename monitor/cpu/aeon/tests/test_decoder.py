"""Decoder behaviour: widths, addresses, alignment, and typed unknowns."""

from aeon import decode, decode_region
from aeon.encoding import Flow
from aeon.isa import width_for_first_byte

# A 31-byte callee-save subroutine (project-macaw's documented example).
PROGRAM = bytes.fromhex("fc21fff00d210c0d4108994a8c648c6a1c63050d410a0d210efc2100108529")
EXPECTED = [
    "bg.addi r1, r1, -16",
    "bn.sw 12(r1), r9",
    "bn.sw 8(r1), r10",
    "bt.movi r10, 10",
    "bt.add r3, r4",
    "bt.add r3, r10",
    "bn.addi r3, r3, 5",
    "bn.lwz r10, 8(r1)",
    "bn.lwz r9, 12(r1)",
    "bg.addi r1, r1, 16",
    "bt.jr r9",
]


def test_reference_program_decodes_exactly():
    out = list(decode_region(PROGRAM, 0))
    assert [i.text for i in out] == EXPECTED
    assert sum(i.length for i in out) == len(PROGRAM)  # no gaps, no overrun


def test_addresses_are_tracked():
    out = list(decode_region(PROGRAM, 0, base=0x80000200))
    assert out[0].addr == 0x80000200
    assert out[1].addr == 0x80000200 + 4


def test_width_from_first_byte():
    assert width_for_first_byte(0x00) == 3
    assert width_for_first_byte(0x7F) == 3
    assert width_for_first_byte(0x80) == 2
    assert width_for_first_byte(0x9F) == 2
    assert width_for_first_byte(0xA0) == 4
    assert width_for_first_byte(0xFF) == 4


def test_unknown_word_keeps_its_bytes_and_width():
    ins = decode(b"\xe0\x00\x00\x00", 0)  # opcode 0x38: no form
    assert (ins.known, ins.mnemonic, ins.length, ins.raw) == (
        False,
        "unknown",
        4,
        b"\xe0\x00\x00\x00",
    )
    assert ins.flow is None and ins.targets == () and ins.written == ()


def test_decoded_instruction_exposes_flow_targets_and_writes():
    call = decode(bytes.fromhex("e400017e"), 0, base=0x200A)
    assert (call.flow, call.targets) == (Flow.CALL, (0x20C9,))
    load = decode(bytes.fromhex("0d410a"), 0)  # bn.lwz r10, 8(r1)
    assert load.written == (10,)
    store = decode(bytes.fromhex("0d210c"), 0)  # bn.sw 12(r1), r9
    assert store.written == ()


def test_load_multiple_writes_its_register_run():
    # bn.mlwz r4, 0(r1), c=3 -> eight registers r4..r11
    ins = decode((0x0C << 18 | 4 << 13 | 1 << 8 | 3).to_bytes(3, "big"), 0)
    assert ins.mnemonic == "bn.mlwz"
    assert ins.written == tuple(range(4, 12))
