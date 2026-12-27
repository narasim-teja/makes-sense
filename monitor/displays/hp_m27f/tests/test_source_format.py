"""The flash source format load_font reads, and how font_put_byte turns it
into the font-RAM format. No dump needed."""

import random

import pytest
from mt9700 import osd as engine

from hp_m27f import osd


def test_triplet_layout():
    # Rows A = 0xABC and B = 0x123 pack as b0 = B's top nibble | A's top nibble.
    rows = [[(w >> (11 - x)) & 1 for x in range(12)] for w in (0xABC, 0x123)] + [[0] * 12] * 16
    assert osd.pack_source(rows, 1)[:3] == bytes((0x1A, 0xBC, 0x23))


@pytest.mark.parametrize("bpp", engine.BPPS)
def test_source_format_round_trips(bpp):
    rng = random.Random(bpp)
    rows = [[rng.randrange(1 << bpp) for _ in range(12)] for _ in range(18)]
    data = osd.pack_source(rows, bpp)
    assert len(data) == engine.cell_bytes(bpp)
    assert osd.unpack_source(data, bpp) == rows


def firmware_put_bytes(src: bytes, mode: int) -> bytes:
    """font_put_byte (0x4091B), transcribed instruction by instruction from
    the disassembly: what it writes to font RAM for a stream of source bytes."""
    out = bytearray()
    if mode == 0:  # 0x40A28: two 12-bit rows into one word
        for b0, b1, b2 in zip(src[0::3], src[1::3], src[2::3], strict=True):
            w = (b0 & 0xF) << 20 | b1 << 12 | (b0 & 0xF0) << 4 | b2
            out += w.to_bytes(3, "big")
    elif mode == 1:  # 0x40A7A: two planes, 12 pixels, 2 bits each
        for b0, b1, b2 in zip(src[0::3], src[1::3], src[2::3], strict=True):
            r5, r24 = (b0 & 0xF) << 8 | b1, (b0 & 0xF0) << 4 | b2
            w = 0
            for k in range(12):
                m = 0x800 >> k
                w = w << 2 | (1 if r5 & m else 0) | (2 if r24 & m else 0)
            out += w.to_bytes(3, "big")
    else:  # 0x4097E: nine bytes, three words of 8 pixels x 3 bits
        for i in range(0, len(src), 9):
            b = src[i : i + 9]
            planes = [
                (
                    ((b[0] << 4) + (b[1] >> 4)) & 0xFF,
                    ((b[0] & 0xF0) + (b[2] >> 4)) & 0xFF,
                    ((b[3] << 4) + (b[4] >> 4)) & 0xFF,
                ),
                (
                    ((b[1] << 4) + (b[3] >> 4)) & 0xFF,
                    ((b[2] << 4) + (b[6] & 0xF)) & 0xFF,
                    ((b[4] << 4) + (b[6] >> 4)) & 0xFF,
                ),
                (b[5], b[7], b[8]),
            ]
            for r25, r24, r23 in planes:
                w = 0
                for k in range(8):
                    m = 0x80 >> k
                    w = (
                        w << 3
                        | (1 if r25 & m else 0)
                        | (2 if r24 & m else 0)
                        | (4 if r23 & m else 0)
                    )
                out += w.to_bytes(3, "big")
    return bytes(out)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_the_two_rules_reproduce_font_put_byte(mode):
    bpp = osd.bpp_of_mode(mode)
    rng = random.Random(mode)
    for _ in range(50):
        src = bytes(rng.randrange(256) for _ in range(engine.cell_bytes(bpp)))
        assert engine.pack_ram(osd.unpack_source(src, bpp), bpp) == firmware_put_bytes(src, mode)


def test_pack_rejects_what_does_not_fit():
    with pytest.raises(ValueError):
        osd.pack_source([[2] * 12] * 18, 1)
    with pytest.raises(ValueError):
        osd.pack_source([[0] * 12] * 17, 1)
    with pytest.raises(ValueError):
        osd.unpack_source(bytes(80), 3)
