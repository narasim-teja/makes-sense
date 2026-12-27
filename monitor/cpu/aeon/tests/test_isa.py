"""The AEON R2 table against evidence that does not come from this package.

1. Vendor vectors: bytes and meanings from the vendor objdump listing in
   AEONR2CONS (src/test/smoke/smoke.objdump, at 0x200000), restated in our
   syntax. Objdump prints `b.` for every width; ours names the width.
2. Bit-arithmetic vectors, for the encodings that are easiest to get wrong. Each
   word is built here from the documented field layout with plain shifts, not
   through our table, so a wrong table entry cannot make it pass.
3. Whole-table property: every form encodes and decodes its extreme operand
   values to themselves, and the decoder picks that same form back.
"""

import pytest

from aeon import ISA, assemble, decode, decode_region
from aeon.encoding import ADDRESS_MASK, Imm, Reg, Target

VENDOR_BASE = 0x200000
VENDOR = [  # (hex, our text) in address order
    ("9c38", "bt.addi r1, -8"),
    ("0d2104", "bn.sw 4(r1), r9"),
    ("0d6100", "bn.sw 0(r1), r11"),
    ("c0600401", "bg.movhi r3, 0x20"),
    ("fc63008c", "bg.addi r3, r3, 140"),
    ("280023", "bn.jal 0x200033"),
    ("c1600401", "bg.movhi r11, 0x20"),
    ("fd6b0080", "bg.addi r11, r11, 128"),
    ("0c8b06", "bn.lwz r4, 4(r11)"),
    ("8c64", "bt.add r3, r4"),
    ("0c6b08", "bn.sw 8(r11), r3"),
    ("fca07000", "bg.addi r5, r0, 28672"),
    ("8c65", "bt.add r3, r5"),
    ("0d6102", "bn.lwz r11, 0(r1)"),
    ("0d2106", "bn.lwz r9, 4(r1)"),
    ("9c28", "bt.addi r1, 8"),
    ("8529", "bt.jr r9"),
    ("1c8300", "bn.addi r4, r3, 0"),
    ("10a400", "bn.lbz r5, 0(r4)"),
    ("20a01c", "bn.beqi r5, 0, 0x200040"),
    ("9c81", "bt.addi r4, 1"),
    ("93f8", "bt.j 0x200036"),
    ("40641d", "bn.sub r3, r4, r3"),
    ("8529", "bt.jr r9"),
]
VENDOR_BYTES = bytes.fromhex("".join(h for h, _ in VENDOR))


def test_vendor_listing_decodes_exactly():
    out = list(decode_region(VENDOR_BYTES, 0, base=VENDOR_BASE))
    assert [i.text for i in out] == [t for _, t in VENDOR]
    assert [i.raw.hex() for i in out] == [h for h, _ in VENDOR]


def test_vendor_listing_assembles_exactly():
    assert assemble("\n".join(t for _, t in VENDOR), base=VENDOR_BASE) == VENDOR_BYTES


def test_vendor_listing_with_labels():
    # The same program as written by hand: targets as labels, not addresses.
    src = "\n".join(t for _, t in VENDOR)
    src = src.replace("bn.jal 0x200033", "bn.jal strlen").replace("bt.j 0x200036", "bt.j loop")
    src = src.replace("bn.beqi r5, 0, 0x200040", "bn.beqi r5, 0, done")
    src = src.replace("bn.addi r4, r3, 0", "strlen: bn.addi r4, r3, 0")
    src = src.replace("bn.lbz r5, 0(r4)", "loop: bn.lbz r5, 0(r4)")
    src = src.replace("bn.sub r3, r4, r3", "done: bn.sub r3, r4, r3")
    assert assemble(src, base=VENDOR_BASE) == VENDOR_BYTES


# ghidra-aeon's SLEIGH comments record these words from real firmware.
GHIDRA = [
    (0x200A, "e400017e", "bg.jal 0x20c9"),
    (0, "0c8110", "bn.sw 16(r1), r4"),
    (0, "506001", "bn.ori r3, r0, 0x1"),
    (0, "c8c71e00", "bg.ori r6, r7, 0x1e00"),
    (0, "c060011d", "bg.mtspr r0, r3, 0x11"),
]


@pytest.mark.parametrize(("addr", "hexword", "text"), GHIDRA)
def test_ghidra_aeon_vectors(addr, hexword, text):
    assert decode(bytes.fromhex(hexword), 0, base=addr).text == text


def w(width, *fields):
    """A word from (value, lowest bit) pairs."""
    word = 0
    for value, lo in fields:
        word |= value << lo
    return word.to_bytes(width, "big")


BIT_VECTORS = [
    # 0x39 is the 32-bit call/jump (0x38 is unassigned); displacement in bytes.
    (0x1000, w(4, (0x39, 26), (0x40 & 0x1FFFFFF, 1), (0, 0)), "bg.jal 0x1040"),
    (0x1000, w(4, (0x39, 26), (-6 & 0x1FFFFFF, 1), (1, 0)), "bg.j 0xffa"),
    # Every pc-relative field is a byte displacement from this instruction.
    (0x1000, w(2, (0x24, 10), (-3 & 0x3FF, 0)), "bt.j 0xffd"),
    (0x1000, w(3, (0x0B, 18), (5, 0)), "bn.j 0x1005"),
    (0x1000, w(3, (0x08, 18), (-5 & 0xFFFF, 2), (1, 0)), "bn.bf 0xffb"),
    # bn.beqi's 3-bit immediate is signed.
    (0x100, w(3, (0x08, 18), (5, 13), (0b111, 10), (7, 2), (0, 0)), "bn.beqi r5, -1, 0x107"),
    # bn.sh / bg.sh: offset is bits above bit 0, in halfwords.
    (0, w(3, (0x03, 18), (4, 13), (1, 8), (0b0001010, 1), (1, 0)), "bn.sh 20(r1), r4"),
    (0, w(3, (0x03, 18), (4, 13), (1, 8), (0b0000011, 1), (1, 0)), "bn.sh 6(r1), r4"),
    (0, w(4, (0x3B, 26), (4, 21), (1, 16), (3, 1), (1, 0)), "bg.sh 6(r1), r4"),
    # 0x02 splits into lhs / lhz on bit 0.
    (0, w(3, (0x02, 18), (3, 13), (1, 8), (2, 1), (0, 0)), "bn.lhs r3, 4(r1)"),
    (0, w(3, (0x02, 18), (3, 13), (1, 8), (2, 1), (1, 0)), "bn.lhz r3, 4(r1)"),
    # 0x34 / 0x35 carry a condition and a second operand.
    (0x1000, w(4, (0x34, 26), (3, 21), (-2 & 0x1F, 16), (16, 3), (6, 0)), "bg.bnei r3, -2, 0x1010"),
    (0x1000, w(4, (0x35, 26), (3, 21), (4, 16), (16, 3), (2, 0)), "bg.beq r3, r4, 0x1010"),
    (0x1000, w(4, (0x35, 26), (-8 & 0x7FFFFF, 3), (3, 0)), "bg.bf 0xff8"),
    # Sign-extended immediates.
    (0, w(4, (0x36, 26), (3, 21), (4, 16), (0xFFFF, 0)), "bg.xori r3, r4, -1"),
    (0, w(4, (0x30, 26), (3, 21), (0xFFFF, 5), (0, 0)), "bg.sfeqi r3, -1"),
    (0, w(2, (0x25, 10), (3, 5), (0x1F, 0)), "bt.movhi r3, 0x1f"),  # this one is unsigned
    # 0x0D is store-multiple, not movhi. Its offset is unsigned, so it prints in hex.
    (0, w(3, (0x0D, 18), (9, 13), (1, 8), (2, 2), (1, 0)), "bn.msw 0x8(r1), r9, 0x1"),
    # 0x20 with a register in bits [9:5] is bt.stack; trap/nop need zero there.
    (0, w(2, (0x20, 10), (9, 5), (3, 1), (0, 0)), "bt.stack r9, 0x3, 0x0"),
    (0, w(2, (0x20, 10), (3, 1), (1, 0)), "bt.nop 3"),
    # lbz with rD = 0 is pclwz.
    (0, w(3, (0x04, 18), (1, 8), (4, 0)), "bn.pclwz 4(r1)"),
    (0, w(4, (0x3C, 26), (1, 16), (4, 0)), "bg.pclwz 4(r1)"),
    # Vendor names.
    (0, w(3, (0x06, 18), (2, 13), (1, 8), (1, 0)), "bn.sb 1(r1), r2"),
    (0, w(4, (0x30, 26), (3, 21), (1, 5), (7 << 1, 0)), "bg.sfgtui r3, 1"),
    (0, w(4, (0x37, 26), (3, 21), (4, 16), (1, 0)), "bg.addic r3, r4, 1"),
    (0, w(3, (0x10, 18), (3, 13), (4, 8), (5, 3), (3, 0)), "bn.mul r3, r4, r5"),
]


@pytest.mark.parametrize(("addr", "raw", "text"), BIT_VECTORS, ids=[t for _, _, t in BIT_VECTORS])
def test_words_built_bit_by_bit(addr, raw, text):
    ins = decode(raw, 0, base=addr)
    assert ins.text == text
    assert assemble(text, base=addr) == raw


def test_opcode_0x38_is_unassigned():
    ins = decode(w(4, (0x38, 26)), 0)
    assert not ins.known
    assert ins.length == 4


def _extremes(kind, width, addr):
    """Smallest and largest operand value a field can hold."""
    if isinstance(kind, Reg):
        return (1 if kind.nonzero else 0), 31
    if isinstance(kind, Imm):
        lo, hi = (
            (-(1 << (width - 1)), (1 << (width - 1)) - 1) if kind.signed else (0, (1 << width) - 1)
        )
        return lo * kind.scale, hi * kind.scale
    assert isinstance(kind, Target)
    return [(addr + d) & ADDRESS_MASK for d in (-(1 << (width - 1)), (1 << (width - 1)) - 1)]


@pytest.mark.parametrize("form", ISA.forms, ids=[f.mnemonic for f in ISA.forms])
def test_every_form_round_trips_its_extremes(form):
    addr = 0x40000
    ends = {c: _extremes(f.kind, f.width, addr) for c, f in form.fields.items()}
    for pick in (0, 1):
        values = {c: e[pick] for c, e in ends.items()}
        word = form.encode(values, addr)
        assert ISA.match(word, form.width, addr) == (form, values)
        text = form.format(values)
        assert form.parse(text, {}) == values
