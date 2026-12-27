"""The OpenRISC translation, on hand-written GCC-style assembly: each rule, run in the
emulator against what OpenRISC would compute."""

import random

import pytest

from aeon import harness, openrisc
from aeon.openrisc import TranslateError

BASE, RAM = 0x100000, range(0x200000, 0x204000)
STACK = RAM.stop - 16
MASK = 0xFFFFFFFF


def build(*sources: str) -> openrisc.Linked:
    return openrisc.link({f"u{k}.s": s for k, s in enumerate(sources)}, base=BASE, ram=RAM)


def run(program, name, *args):
    return harness.call(harness.Memory(program, RAM), name, *args, stack=STACK)[0]


def s32(x):
    x &= MASK
    return x - (1 << 32) if x >> 31 else x


def fn(name: str, body: str) -> str:
    return f"\t.global {name}\n{name}:\n{body}"


def test_a_slot_moves_above_a_jump_and_a_return():
    p = build(
        fn(
            "f",
            """
	l.j .L1
	l.ori r11, r0, 5
	l.ori r11, r0, 9
.L1:
	l.jr r9
	l.addi r11, r11, 1
""",
        )
    )
    assert run(p, "f") == 6


@pytest.mark.parametrize("a", [3, 7])
def test_a_compare_in_a_branch_slot_runs_on_both_paths(a):
    # if (a < 5) goto L; the slot sets the flag from r3 == 7 whichever way it goes
    p = build(
        fn(
            "f",
            """
	l.sflesi r3, 4
	l.bf .L1
	l.sfeqi r3, 7
	l.ori r11, r0, 100
	l.bnf .L2
	 l.nop
	l.addi r11, r11, 1
.L2:
	l.jr r9
	 l.nop
.L1:
	l.ori r11, r0, 200
	l.bnf .L3
	 l.nop
	l.addi r11, r11, 1
.L3:
	l.jr r9
	 l.nop
""",
        )
    )
    taken, equal = a <= 4, a == 7
    assert run(p, "f", a) == (200 if taken else 100) + equal


def test_a_trampoline_stays_inside_its_function():
    body = """
	l.sfeqi r3, 0
	l.bf .L1
	l.sfeqi r4, 0
	l.jr r9
	 l.nop
.L1:
	l.jr r9
	 l.nop
"""
    p = build(fn("f", body) + fn("g", "\tl.jr r9\n\t l.nop\n"))
    slot = next(n for n in p.symbols if "slot" in n)
    assert p["f"] < p[slot] < p.ends["f"] == p["g"]


_RELATIONS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "gts": lambda a, b: s32(a) > s32(b),
    "ges": lambda a, b: s32(a) >= s32(b),
    "lts": lambda a, b: s32(a) < s32(b),
    "les": lambda a, b: s32(a) <= s32(b),
    "gtu": lambda a, b: a > b,
    "geu": lambda a, b: a >= b,
    "ltu": lambda a, b: a < b,
    "leu": lambda a, b: a <= b,
}
EDGES = [0, 1, 2, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, MASK, MASK - 1, 0xFFFF8000]


def compare(mnemonic, b):
    return fn(
        "f",
        f"""
	{mnemonic} r3, {b}
	l.ori r11, r0, 1
	l.bf .L1
	 l.nop
	l.ori r11, r0, 0
.L1:
	l.jr r9
	 l.nop
""",
    )


@pytest.mark.parametrize("rel", sorted(_RELATIONS))
def test_every_register_compare_means_what_it_does_on_openrisc(rel):
    p = build(compare(f"l.sf{rel}", "r4"))
    rng = random.Random(rel)
    values = EDGES + [rng.getrandbits(32) for _ in range(40)]
    for a in values:
        for b in rng.sample(values, 8):
            assert run(p, "f", a, b) == _RELATIONS[rel](a, b), (rel, hex(a), hex(b))


@pytest.mark.parametrize("rel", sorted(_RELATIONS))
@pytest.mark.parametrize("imm", [-32768, -32767, -1, 0, 1, 2, 127, 128, 32767])
def test_every_immediate_compare_means_what_it_does_on_openrisc(rel, imm):
    p = build(compare(f"l.sf{rel}i", imm))
    b = imm & MASK
    for a in EDGES + [b, (b + 1) & MASK, (b - 1) & MASK]:
        assert run(p, "f", a) == _RELATIONS[rel](a, b), (rel, imm, hex(a))


def test_relocations_reach_constants_written_little_endian():
    p = build(
        fn(
            "f",
            """
	l.movhi r3, ha(.LC0)
	l.lwz r11, lo(.LC0)(r3)
	l.movhi r4, hi(.LC0+4)
	l.ori r4, r4, lo(.LC0+4)
	l.lhz r5, 0(r4)
	l.add r11, r11, r5
	l.jr r9
	 l.nop
	.section .rodata
	.align 4
.LC0:
	.long 0x12345678
	.short 0x0102
""",
        )
    )
    off = p[".LC0"] if ".LC0" in p.symbols else next(v for k, v in p.symbols.items() if "LC0" in k)
    assert p.image[off - BASE : off - BASE + 6] == bytes.fromhex("785634120201")
    assert run(p, "f") == 0x12345678 + 0x0102


def test_ha_and_lo_add_up_when_the_low_half_is_negative():
    big = "\t.section .rodata\n\t.zero 0x9000\n.LX:\n\t.long 77\n"
    p = build(
        fn("f", "\tl.movhi r3, ha(.LX)\n\tl.lwz r11, lo(.LX)(r3)\n\tl.jr r9\n\t l.nop\n" + big)
    )
    assert run(p, "f") == 77


def test_bss_takes_ram_and_a_pointer_to_it_works():
    p = build(
        fn(
            "f",
            """
	l.movhi r4, ha(counter)
	l.lwz r11, lo(counter)(r4)
	l.addi r11, r11, 1
	l.sw lo(counter)(r4), r11
	l.jr r9
	 l.nop
	.section .bss
	.align 4
counter:
	.zero 4
""",
        )
    )
    assert p.bss == range(RAM.start, RAM.start + 4)
    m = harness.Memory(p, RAM)
    assert [harness.call(m, "f", stack=STACK)[0] for _ in range(3)] == [1, 2, 3]


def test_a_units_own_names_do_not_meet_another_units():
    one = fn("f", "\tl.movhi r3, ha(k)\n\tl.lwz r11, lo(k)(r3)\n\tl.jr r9\n\t l.nop\n")
    two = fn("g", "\tl.movhi r3, ha(k)\n\tl.lwz r11, lo(k)(r3)\n\tl.jr r9\n\t l.nop\n")
    data = "\t.section .rodata\n\t.align 4\nk:\n\t.long {}\n"
    p = build(one + data.format(1), two + data.format(2))
    assert (run(p, "f"), run(p, "g")) == (1, 2)


def test_each_instruction_takes_its_shortest_form():
    p = build(fn("f", "\tl.addi r3, r3, 1\n\tl.or r11, r3, r3\n\tl.jr r9\n\t l.nop\n"))
    assert p.listing.split("\n")[1:4] == ["    bt.addi r3, 1", "    bt.mov r11, r3", "    bt.jr r9"]
    assert run(p, "f", 41) == 42


@pytest.mark.parametrize(
    "source",
    [
        "\t.data\nx:\n\t.long 1\n",
        fn("f", "\tl.lwa r3, 0(r4)\n"),
        fn("f", "\tl.jal g\n\tl.ori r9, r0, 0\n"),
        fn("f", "\tl.jr r3\n\tl.ori r3, r0, 0\n"),
        fn("f", "\tl.j .L1\n.L1:\n\tl.nop\n"),
        fn("f", "\tl.jr r9\n"),
        fn("f", "\t.weird 3\n"),
        fn("f", "\tl.movhi r3, ha(nowhere)\n\tl.jr r9\n\t l.nop\n"),
    ],
)
def test_what_it_does_not_understand_is_refused(source):
    with pytest.raises(TranslateError):
        build(source)


def test_a_bound_no_immediate_holds_goes_through_the_scratch_register():
    p = build(compare("l.sfltsi", -32768))
    assert "r10" in p.listing
    assert [run(p, "f", a) for a in (0x80000000, 0xFFFF7FFF, 0xFFFF8000, 0)] == [1, 1, 0, 0]


def test_the_scratch_register_is_refused_in_the_input():
    with pytest.raises(TranslateError, match="r10"):
        build(fn("f", "\tl.ori r10, r0, 1\n\tl.jr r9\n\t l.nop\n"))


def test_a_set_label_marks_its_place():
    p = build(
        fn(
            "f",
            "\tl.movhi r3, ha(.LANCHOR0)\n\tl.lhz r11, lo(.LANCHOR0+2)(r3)\n\tl.jr r9\n\t l.nop\n\t.section .rodata\n\t.set .LANCHOR0,. + 0\n\t.short 1\n\t.short 9\n",
        )
    )
    assert run(p, "f") == 9


def test_a_set_to_another_symbol_is_its_address():
    # GCC folds identical constant tables into one: .set second, first
    p = build(
        fn(
            "f",
            "\tl.movhi r3, ha(second)\n\tl.lhz r11, lo(second+2)(r3)\n\tl.jr r9\n\t l.nop\n\t.section .rodata\nfirst:\n\t.short 1\n\t.short 7\n\t.set second,first\n",
        )
    )
    assert run(p, "f") == 7 and p["_u0_second"] == p["_u0_first"]  # local: the unit's own names


def test_a_read_at_another_width_than_its_write_is_caught():
    p = build(
        fn(
            "f",
            """
	l.sw 0(r3), r4
	l.lbz r11, 0(r3)
	l.jr r9
	 l.nop
""",
        )
    )
    with pytest.raises(harness.MixedWidth):
        run(p, "f", RAM.start + 64, 0x11223344)


def test_a_hash_inside_a_string_is_a_byte_not_a_comment():
    # GCC writes the bytes 0x11 0x23 0x33 as "\021#3"
    unit = openrisc.parse(
        '\t.section\t.rodata\nt:\n\t.ascii\t"\\021#3" # a comment\n\t.ascii\t"a\\"#b"\n', "t.s"
    )
    data = b"".join(d.raw for d in unit.rodata if isinstance(d, openrisc.Data))
    assert data == bytes([0x11, 0x23, 0x33]) + b'a"#b'


def test_a_string_directive_that_does_not_parse_is_refused():
    with pytest.raises(openrisc.TranslateError):
        openrisc.parse('\t.section\t.rodata\n\t.ascii\t"open\n', "t.s")
