"""aeon.gcc.split_spills: a part of a word read back from the stack, in GCC's assembly. No compiler needed."""

from aeon import gcc


def test_a_part_of_a_word_read_from_the_stack_is_refused():
    whole = "f:\n\tl.addi\tr1, r1, -8\n\tl.sw\t4(r1), r3\n"
    assert gcc.split_spills(whole + "\tl.lwz\tr4, 4(r1)\n") == []
    assert gcc.split_spills(whole + "\tl.lhz\tr4, 6(r1)\n") == ["f: l.lhz\tr4, 6(r1)"]
    assert gcc.split_spills(whole + "\tl.lbz\tr4, 11(r1)\n") == [
        "f: l.lbz\tr4, 11(r1)"
    ]  # a caller's word
    byte = "f:\n\tl.addi\tr1, r1, -8\n\tl.sb\t4(r1), r3\n\tl.lbz\tr4, 4(r1)\n"
    assert gcc.split_spills(byte) == []
