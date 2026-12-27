"""The emulator runs code by the semantics tables and refuses what they do
not describe."""

import pytest

from aeon import assemble
from aeon.emulate import Machine, Unsupported


def machine(code: bytes, base: int, memory: dict[int, int]) -> Machine:
    def fetch(a: int) -> bytes:
        off = a - base
        return code[off : off + 4] + bytes(4)

    def load(a: int, w: int) -> int:
        return int.from_bytes(bytes(memory.get(a + i, 0) for i in range(w)), "little")

    def store(a: int, w: int, x: int) -> None:
        for i in range(w):
            memory[a + i] = (x >> 8 * i) & 0xFF

    return Machine(fetch, load, store)


def test_a_counter_in_memory_counts_and_the_jump_ends_the_run():
    src = """
        bg.movhi r23, 0xA020
        bg.lhz r24, 0x3B7C(r23)
        bt.addi r24, 1
        bg.sh 0x3B7C(r23), r24
        bg.j 0x13097
    """
    code = assemble(src, base=0x3000)
    mem = {0xA0203B7C: 0xFF, 0xA0203B7D: 0x00}
    m = machine(code, 0x3000, mem)
    assert m.run(0x3000, until=lambda pc: pc == 0x13097) == 0x13097
    assert (mem[0xA0203B7C], mem[0xA0203B7D]) == (0x00, 0x01)


def test_a_loop_runs_its_count_and_compare_branches_decide():
    src = """
        bg.movhi r29, 0
        bg.ori r29, r29, 5
        bg.movhi r30, 0
    loop:
        bt.addi r30, 3
        bt.addi r29, -1
        bg.bnei r29, 0, loop
        bg.movhi r25, 0
        bg.ori r25, r25, 15
        bg.beq r30, r25, good
        bg.j 0x100
    good:
        bg.j 0x200
    """
    m = machine(assemble(src, base=0x3000), 0x3000, {})
    assert m.run(0x3000, until=lambda pc: pc in (0x100, 0x200)) == 0x200
    assert m.regs[30] == 15


def test_signed_loads_extend_and_byte_stores_truncate():
    src = """
        bg.movhi r2, 0
        bg.lbs r3, 0x10(r2)
        bg.sb 0x11(r2), r3
        bg.j 0x100
    """
    mem = {0x10: 0x80}
    m = machine(assemble(src, base=0x3000), 0x3000, mem)
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert m.regs[3] == 0xFFFFFF80
    assert mem[0x11] == 0x80


def test_multiply_is_signed_and_spr_reads_come_from_the_machine():
    src = """
        bg.movhi r2, 0
        bg.lbs r3, 0x10(r2)
        bg.lbs r4, 0x11(r2)
        bn.mul r5, r3, r4
        bg.ori r6, r0, 0x5001
        bg.mfspr r7, r6, 0x0
        bg.j 0x100
    """
    m = machine(assemble(src, base=0x3000), 0x3000, {0x10: 0xFD, 0x11: 7})
    m.spr = lambda n: 0x1234 if n == 0x5001 else 0
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert m.regs[5] == (-21) & 0xFFFFFFFF
    assert m.regs[7] == 0x1234


def test_byte_lanes_come_out_signed_by_shift_and_extend():
    src = """
        bg.movhi r2, 0
        bg.lwz r3, 0x10(r2)
        bn.extbs r4, r3
        bn.srli r5, r3, 8
        bn.extbs r5, r5
        bn.srli r6, r3, 16
        bn.extbz r6, r6
        bn.srai r7, r3, 24
        bn.exths r8, r3
        bg.j 0x100
    """
    mem = dict(enumerate(bytes.fromhex("ff7f80fe"), start=0x10))  # word 0xFE807FFF
    m = machine(assemble(src, base=0x3000), 0x3000, mem)
    m.run(0x3000, until=lambda pc: pc == 0x100)
    signed = [x - (1 << 32) if x >> 31 else x for x in m.regs[4:9]]
    assert signed == [-1, 127, 0x80, -2, 0x7FFF]


def test_mtspr_goes_to_the_machine_and_cache_ops_are_recorded():
    src = """
        bg.ori r3, r0, 0x11
        bg.ori r4, r0, 0x801f
        bg.mtspr r3, r4, 0x0
        bg.ori r5, r0, 0x40
        bg.invalidate_line 0(r5), 1
        bg.j 0x100
    """
    written = []
    m = machine(assemble(src, base=0x3000), 0x3000, {})
    m.spr_write = lambda n, x: written.append((n, x))
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert written == [(0x11, 0x801F)]
    assert m.cache_ops == [("bg.invalidate_line", 0x40, 1)]


def test_a_call_links_and_a_register_jump_returns():
    src = """
        bg.jal sub
        bg.j 0x100
    sub:
        bt.movi r3, 7
        bt.jr r9
    """
    m = machine(assemble(src, base=0x3000), 0x3000, {})
    assert m.run(0x3000, until=lambda pc: pc == 0x100) == 0x100
    assert (m.regs[3], m.regs[9]) == (7, 0x3004)


def test_a_conditional_move_follows_the_flag():
    src = """
        bg.ori r4, r0, 7
        bg.ori r5, r0, 9
        bn.sfgtui r4, 3
        bn.cmov r6, r4, r5
        bn.sfgtui r4, 8
        bn.cmov r7, r4, r5
        bg.j 0x100
    """
    m = machine(assemble(src, base=0x3000), 0x3000, {})
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert (m.regs[6], m.regs[7]) == (7, 9)


def test_nand_of_a_register_with_itself_is_not():
    src = """
        bg.ori r4, r0, 0x0F0F
        bn.nand r5, r4, r4
        bg.j 0x100
    """
    m = machine(assemble(src, base=0x3000), 0x3000, {})
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert m.regs[5] == 0xFFFFF0F0


def test_an_instruction_the_tables_do_not_describe_stops_the_run():
    m = machine(assemble("bn.divu r3, r4, r5", base=0x3000), 0x3000, {})
    with pytest.raises(Unsupported):
        m.step(0x3000)


def test_a_loop_that_never_ends_is_caught():
    m = machine(assemble("here: bg.j here", base=0x3000), 0x3000, {})
    with pytest.raises(RuntimeError):
        m.run(0x3000, until=lambda pc: False, limit=100)


@pytest.mark.parametrize(
    "op,a,b,q",
    [
        ("bn.divu", 0xFFFFFFF9, 2, 0x7FFFFFFC),  # unsigned: a large number
        ("bn.div", 0xFFFFFFF9, 2, 0xFFFFFFFD),  # -7 / 2 = -3, toward zero
        ("bn.div", 7, 0xFFFFFFFE, 0xFFFFFFFD),
        ("bn.divu", 1022, 7, 146),
    ],
)
def test_divide_truncates_toward_zero(op, a, b, q):
    src = f"""
        bg.movhi r2, 0
        bg.lwz r3, 0x10(r2)
        bg.lwz r4, 0x14(r2)
        {op} r5, r3, r4
        bg.j 0x100
    """
    mem = {0x10 + i: (a >> 8 * i) & 0xFF for i in range(4)}
    mem.update({0x14 + i: (b >> 8 * i) & 0xFF for i in range(4)})
    m = machine(assemble(src, base=0x3000), 0x3000, mem)
    m.run(0x3000, until=lambda pc: pc == 0x100)
    assert m.regs[5] == q
