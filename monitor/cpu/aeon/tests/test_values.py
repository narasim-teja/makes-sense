"""Constant propagation and the program view built on it."""

from aeon import assemble
from aeon.decoder import decode_region
from aeon.program import Program
from aeon.values import Const, Frame, propagate


def known_before_last(src: str) -> dict[int, Const]:
    *_, (_, regs) = propagate(decode_region(assemble(src), 0))
    return dict(regs)


def test_values_flow_through_straight_line_code():
    regs = known_before_last(
        "bg.movhi r3, 0x10\nbg.ori r3, r3, 0x1c68\nbt.movi r4, 3\nbt.mov r5, r4\nbt.nop 0"
    )
    assert regs[3] == Const(0x101C68, True)
    assert regs[4] == regs[5] == Const(3, False)


def test_unknown_writes_forget():
    assert 3 not in known_before_last("bt.movi r3, 1\nbn.lwz r3, 0(r1)\nbt.nop 0")


def test_calls_keep_only_callee_saved_registers():
    regs = known_before_last(
        "bt.movi r3, 1\nbt.movi r10, 2\nbt.movi r22, 3\nbg.jal 0x100\nbt.nop 0"
    )
    assert regs == {10: Const(2, False), 22: Const(3, False)}


def test_branch_targets_start_a_block():
    assert known_before_last("bt.movi r3, 1\nhere: bt.nop 0\nbt.j here\nbt.nop 0") == {}


def test_call_sites_report_constant_arguments():
    src = """
    main:  bg.movhi r3, 0x10
           bg.ori r3, r3, 0x1c68
           bt.movi r4, 2
           bn.ori r5, r0, 0x1f
           bg.jal write
           bt.jr r9
    write: bt.jr r9
    """
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little")
    write = 4 + 4 + 2 + 3 + 4 + 2  # bytes before the label
    (site,) = p.call_sites[write]
    assert (site.arg(0), site.arg(1), site.arg(2)) == (0x101C68, 2, 0x1F)
    assert p.functions == [write] and p.callers[write] == [site.ins.addr]


def test_a_join_keeps_values_every_path_agrees_on():
    src = """
        bt.movi r10, 7
        bt.movi r4, 1
        bn.bf other
        bt.movi r4, 2
        bt.j join
    other: bt.movi r4, 3
    join:  bt.nop 0
    """
    regs = known_before_last(src)
    assert regs[10] == Const(7, False)  # same on both paths
    assert 4 not in regs  # 2 on one path, 3 on the other


def test_a_loop_counter_is_not_a_constant():
    src = """
        bt.movi r5, 0
    top:  bt.addi r5, 1
        bn.bf top
        bt.nop 0
    """
    assert 5 not in known_before_last(src)


def test_a_jump_to_a_function_entry_is_a_tail_call():
    src = """
    main:  bt.movi r3, 5
           bg.jal f
           bt.movi r3, 6
           bt.j f
    f:     bt.jr r9
    """
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little")
    f = 2 + 4 + 2 + 2
    sites = p.call_sites[f]
    assert [(s.arg(0), s.tail) for s in sites] == [(5, False), (6, True)]
    assert len(p.callers[f]) == 2


def test_a_spilled_register_comes_back_from_the_stack():
    src = """
    main:  bt.movi r3, 6
           bg.jal f
           bt.jr r9
    f:     bt.addi r1, -8
           bn.sw 4(r1), r3
           bg.jal g
           bn.lwz r7, 4(r1)
           bt.nop 0
    g:     bt.jr r9
    """
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little")
    f = 2 + 4 + 2
    *_, (last, regs) = p.specialize(f, {3: 6})
    assert last.text == "bt.nop 0"
    assert regs[7] == Const(6, False)  # spilled at 4(r1), reloaded after the call
    assert regs[1] == Frame(-8)


def test_a_byte_store_forgets_the_word_slot():
    src = "f: bt.addi r1, -4\nbn.sw 0(r1), r3\nbn.sb 1(r1), r4\nbn.lwz r7, 0(r1)\nbt.nop 0"
    code = assemble(src)
    *_, (_, regs) = Program(code, [(0, len(code))], data_order="little").specialize(0, {3: 6, 4: 1})
    assert 7 not in regs


def test_specialized_calls_see_the_arguments():
    src = """
    f:  bn.slli r4, r3, 0x5
        bg.ori r3, r0, 0x1d00
        bt.add r3, r4
        bg.jal g
        bt.jr r9
    g:  bt.jr r9
    """
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little")
    (site,) = p.calls_from(0, {3: 6})
    assert site.arg(0) == 0x1D00 + 6 * 32


def test_a_decided_branch_follows_only_the_edge_that_can_run():
    src = """
        bt.movi r3, 5
        bt.movi r4, 1
        bn.beqi r3, 2, other
        bt.movi r4, 7
        bt.j join
    other: bt.movi r4, 9
    join:  bt.nop 0
    """
    assert known_before_last(src)[4] == Const(7, False)  # r3 != 2, so 'other' never runs


def test_the_flag_decides_bf_and_cmov():
    src = """
        bt.movi r3, 9
        bn.sfeqi r3, 9
        bn.cmovii r5, 1, 2
        bn.bf yes
        bt.movi r6, 0
        bt.j join
    yes:   bt.movi r6, 1
    join:  bt.nop 0
    """
    regs = known_before_last(src)
    assert regs[5] == Const(1, False)
    assert regs[6] == Const(1, False)


def test_an_undecided_branch_keeps_both_paths():
    src = """
        bn.lwz r3, 0(r1)
        bn.sfeqi r3, 9
        bn.bf yes
        bt.movi r6, 0
        bt.j join
    yes:   bt.movi r6, 1
    join:  bt.nop 0
    """
    assert 6 not in known_before_last(src)


def test_contexts_resolve_arguments_through_callers():
    src = """
    a:     bt.movi r3, 2
           bg.jal mid
           bt.movi r3, 5
           bg.jal mid
           bt.jr r9
    mid:   bt.addi r3, 1
           bg.jal leaf
           bt.jr r9
    leaf:  bt.jr r9
    """
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little")
    leaf = len(code) - 2
    assert [s.arg(0) for s in p.call_sites[leaf]] == [None]  # mid alone does not know r3
    assert sorted(s.arg(0) for s in p.contexts(leaf)) == [3, 6]


def test_find_first_and_last_set_bit():
    regs = known_before_last(
        "bt.movi r3, 12\nbn.ff1 r4, r3\nbn.fl1 r5, r3\nbn.ff1 r6, r0\nbt.nop 0"
    )
    assert (regs[4].value, regs[5].value, regs[6].value) == (3, 4, 0)


def test_a_jump_table_is_read_and_its_cases_keep_the_stack_pointer():
    def program(table: int) -> bytes:
        return assemble(f"""
        main:  bg.jal f
               bt.jr r9
        f:     bt.addi r1, -8
               bg.movhi r6, 0x0
               bg.ori r6, r6, {table:#x}
               bn.slli r7, r3, 0x2
               bt.add r7, r6
               bn.lwz r7, 0(r7)
               bt.jr r7
        zero:  bt.movi r4, 10
               bt.j out
        one:   bt.movi r4, 11
        out:   bt.addi r1, 8
               bt.jr r9
        """)

    size = len(program(0))
    table = (size + 3) & ~3
    code = program(table)
    listing = {i.text: i.addr for i in decode_region(code, 0)}
    cases = [listing["bt.movi r4, 10"], listing["bt.movi r4, 11"]]
    words = b"".join(c.to_bytes(4, "little") for c in cases) + (0xDEAD).to_bytes(4, "little")
    image = code + bytes(table - size) + words
    p = Program(image, [(0, size)], data_order="little")
    (jr,) = [i.addr for i in p.instructions if i.text == "bt.jr r7"]
    assert p.jump_tables == {jr: cases}  # stops at the first word that is not a case
    f = 4 + 2
    regs = {i.addr: r for i, r in p.specialize(f, {})}
    assert regs[cases[1]][1] == Frame(-8)  # a case block knows the stack pointer


def test_an_empty_listing_has_nothing_to_yield():
    assert list(propagate([])) == []
