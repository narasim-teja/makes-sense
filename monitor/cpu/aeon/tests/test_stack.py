"""Worst-case stack depth over the call graph."""

from aeon import assemble
from aeon.program import Program
from aeon.stack import StackAnalysis

SRC = """
main:  bt.addi r1, -4
       bg.jal f
       bg.jal g
       bt.addi r1, 4
       bt.jr r9
f:     bt.addi r1, -16
       bg.jal g
       bn.addi r1, r1, 16
       bt.jr r9
g:     bn.addi r1, r1, -40
       bn.addi r1, r1, 40
       bt.jr r9
"""


def analysis(src: str, **kw) -> tuple[StackAnalysis, dict[str, int]]:
    code = assemble(src)
    p = Program(code, [(0, len(code))], data_order="little", **kw)
    return StackAnalysis(p), p


def test_depth_is_the_deepest_chain_of_frames():
    s, p = analysis(SRC)
    f, g = p.functions  # main (at 0) is not called, so not in functions
    assert s.depth(g).bytes == 40
    assert s.depth(f).bytes == 16 + 40
    d = s.depth(0)
    assert d.bytes == 4 + 16 + 40 and d.chain == (0, f, g) and d.exact


def test_recursion_is_reported_and_its_trip_bounded():
    s, p = analysis("""
    main:  bg.jal r
           bt.jr r9
    r:     bt.addi r1, -8
           bg.jal q
           bt.addi r1, 8
           bt.jr r9
    q:     bt.addi r1, -4
           bg.jal r
           bt.addi r1, 4
           bt.jr r9
    """)
    r, q = p.functions
    d = s.depth(0)
    assert d.recursive and not d.exact
    assert d.bytes == 8 + 4  # once round: the cycle adds nothing countable
    (cycle,) = s.cycles
    assert cycle.functions == {r, q} and cycle.trip == 8 + 4


def test_a_word_kept_below_r1_counts():
    s, _ = analysis("f: bn.sw -4(r1), r10\nbn.lwz r10, -4(r1)\nbt.jr r9", entries=frozenset({0}))
    assert s.depth(0).bytes == 4


def test_an_indirect_call_counts_the_deepest_function_a_pointer_reaches():
    src = """
    main:  bt.addi r1, -4
           bt.jalr r3
           bt.addi r1, 4
           bt.jr r9
    a:     bt.addi r1, -8
           bt.addi r1, 8
           bt.jr r9
    b:     bn.addi r1, r1, -100
           bn.addi r1, r1, 100
           bt.jr r9
    c:     bn.addi r1, r1, -120
           bn.addi r1, r1, 120
           bt.jr r9
    """
    code = assemble(src)
    a, b = 2 + 2 + 2 + 2, 2 + 2 + 2 + 2 + 2 + 2 + 2
    c = b + 3 + 3 + 2
    pad = bytes(-len(code) % 4)
    pointers = b"".join(x.to_bytes(4, "little") for x in (a, b))  # c's address is nowhere
    p = Program(
        code + pad + pointers, [(0, len(code))], data_order="little", entries=frozenset({0})
    )
    assert p.functions == [0, a, b, c]  # found after each return: nothing calls them
    assert p.indirect_entries == {a, b}
    assert StackAnalysis(p).depth(0).bytes == 4 + 100
