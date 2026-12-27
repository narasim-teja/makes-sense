"""The image layout: where the code runs, and the byte order of its data."""

import re

from aeon import decode_region
from aeon.memmap import pair_constants
from aeon.targets import check_image

from hp_m27f.image import CODE, LOAD_OFFSET, RESET, TRAILER, image_end


def test_reset_vector_is_at_0x100(image):
    head = [i.text for i in decode_region(image.bytes, RESET, count=2)]
    assert head == ["bn.ori r3, r0, 0x1", "bg.mtspr r0, r3, 0x11"]


def string_starts(dump: bytes) -> set[int]:
    return {m.start() for m in re.finditer(rb"[\x20-\x7e\r\n]{4,}\x00", dump)}


def test_built_constants_point_at_strings_only_under_the_load_offset(image, dump):
    # Distinct constants (a set), checked at every 4 KB offset.
    starts = string_starts(dump)
    values = {p.value for p in pair_constants(image.program.instructions)}
    hits = {d: sum(1 for v in values if v + d in starts) for d in range(0, 0xC001, 0x1000)}
    assert hits[LOAD_OFFSET] >= 150
    assert all(n < hits[LOAD_OFFSET] / 3 for d, n in hits.items() if d != LOAD_OFFSET)


def test_function_pointer_tables_are_little_endian_under_the_load_offset(image, dump):
    # Count distinct functions pointed at: a table points at many different
    # ones, while a common data value (0x3000, 0x4000) repeats.
    entries = image.program.called  # not functions: some are found from the pointers
    hits = {}
    for order in ("little", "big"):
        words = {int.from_bytes(dump[o : o + 4], order) for o in range(0, len(dump) - 3, 4)}
        for d in range(0, 0xC001, 0x1000):
            hits[order, d] = len({w for w in words if w > 0x100 and w + d - LOAD_OFFSET in entries})
    best = hits["little", LOAD_OFFSET]
    assert best >= 60
    assert all(n < best / 3 for k, n in hits.items() if k != ("little", LOAD_OFFSET))


def test_the_header_end_word_is_where_the_flash_goes_erased(dump):
    end = image_end(dump)
    assert end == 0xA2FC8
    assert 0xFF not in dump[end - TRAILER : end]  # the trailer is data
    assert set(dump[end : (end + 0xFFF) & ~0xFFF]) == {0xFF}  # erased to the next sector


def test_the_code_region_ends_where_its_last_function_returns(image):
    end = CODE[1]
    assert [i.text for i in decode_region(image.bytes, end - 2, count=1)] == ["bt.jr r9"]
    after = check_image(image.bytes, end, 0x1000)  # what follows is data, not code
    assert after.rate < 0.9
