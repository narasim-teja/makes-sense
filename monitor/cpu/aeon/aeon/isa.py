"""The AEON R2 instruction set: widths and every instruction form we decode.

These are facts about the ISA, written here in our own notation (see
`aeon.encoding`). Sources, read November 2026:

- AEONR2CONS (github.com/Ikarus1111a/AEONR2CONS), whose tables are generated
  from the vendor AEON R2 assembler and calibrated against the vendor
  disassembler. Its `isa/aeonR2_opcodes.tsv` gives each form's bits; its
  operand letters in `isa/aeon_isa.json` give each field's sign and scale.
  Where sources disagree, this one wins.
- ghidra-aeon (github.com/shinyquagsire23/ghidra-aeon), an earlier SLEIGH
  module. It agrees on most forms. It is wrong on a few: 0x0D is not a movhi,
  bt.movhi's immediate is unsigned, and 0x3D is bg.lbs plus cache ops.
- The vendor objdump listing in AEONR2CONS `src/test/smoke/` gives byte-exact
  vectors (see tests/test_isa.py).

Checked on the HP M27f's firmware (displays/hp_m27f/tests/test_decoding.py):
every pc-relative target lands on an instruction boundary when displacements
are read as bytes from the instruction's own address.

Width: the first byte's top three bits. `100` is 16-bit (`bt.*`), `0xx` is
24-bit (`bn.*`), and `101`/`110`/`111` are 32-bit (`bg.*`). Words are
big-endian.

Scope: the vendor table's base R2 forms (feature column 1), plus the few
extension forms named below. Anything else decodes as `unknown`.

Field letters: D = destination register, A/B = source registers,
s/u = signed/unsigned immediate (scale 1), t = pc-relative target. Any other
letter has its kind given at the form.
"""

from .encoding import Flow, Form, FormTable, Imm, Reg, Target


def width_for_first_byte(b0: int) -> int:
    """Instruction length in bytes from the first byte's top three bits."""
    prefix = b0 >> 5
    if prefix == 0b100:
        return 2
    if prefix < 0b100:
        return 3
    return 4


DST = Reg(writes=True)
DST_NZ = Reg(writes=True, nonzero=True)  # rD = 0 is another form
SRC_NZ = Reg(nonzero=True)
S = Imm(signed=True)
U = Imm(signed=False)
S2 = Imm(signed=True, scale=2)  # halfword offsets
S4 = Imm(signed=True, scale=4)  # word offsets
U4 = Imm(signed=False, scale=4)

_DEFAULTS = {"D": DST, "A": Reg(), "B": Reg(), "s": S, "u": U, "t": Target()}

# bn.mlwz / bn.msw move 2, 3, 4 or 8 consecutive registers, selected by `c`
# (AEONR2CONS, measured in the vendor simulator).
MULTI_COUNT = (2, 3, 4, 8)


def _form(mnemonic, pattern, template, *, flow=Flow.NONE, writes=None, **kinds):
    letters = {c for c in pattern if c.isalpha()}
    resolved = {c: kinds.get(c, _DEFAULTS.get(c)) for c in letters}
    missing = sorted(c for c, k in resolved.items() if k is None)
    if missing:
        raise ValueError(f"{mnemonic}: no kind for field(s) {missing}")
    return Form(mnemonic, pattern, template, resolved, flow, writes)


def _family(prefix, template, subops, **kw):
    """Forms that share a pattern prefix and differ only in trailing sub-op bits."""
    return [_form(m, prefix + " " + sub, template, **kw) for m, sub in subops]


FORMS = [
    # ---- 16-bit bt.* (100 xxx) ----------------------------------------------
    # 0x20: trap/nop need bits[9:5] = 0; any other register there is bt.stack,
    # which stores (f=0) or loads (f=1) rR at r1 + 4*u.
    _form("bt.trap", "100000 00000 ssss 0", "{s}", flow=Flow.TRAP),
    _form("bt.nop", "100000 00000 ssss 1", "{s}"),
    _form(
        "bt.stack",
        "100000 RRRRR uuuu f",
        "{R}, {u}, {f}",
        R=SRC_NZ,
        f=U,
        writes=lambda v: (v["R"],) if v["f"] else (),
    ),
    # 0x21: register jumps and system ops, selected by the low five bits.
    _form("bt.rfe", "100001 ----- 00000", "", flow=Flow.RETURN),
    _form("bt.ei", "100001 ----- 00001", ""),
    _form("bt.di", "100001 ----- 00010", ""),
    _form("bt.sys", "100001 ----- 00011", "", flow=Flow.TRAP),
    _form("bt.wait", "100001 ----- 00100", ""),
    _form("bt.jalr", "100001 AAAAA 01000", "{A}", flow=Flow.CALL_REG),
    _form("bt.jr", "100001 AAAAA 01001", "{A}", flow=Flow.JUMP_REG),
    *_family(
        "100001 AAAAA",
        "{A}",
        [
            ("bt.sfgtui_minus32769", "10000"),
            ("bt.sfleui_minus32769", "10001"),
            ("bt.sfgtsi_minus32769", "10010"),
            ("bt.sflesi_minus32769", "10011"),
        ],
    ),
    _form("bt.mov", "100010 DDDDD AAAAA", "{D}, {A}"),
    _form("bt.add", "100011 DDDDD AAAAA", "{D}, {A}"),
    _form("bt.j", "100100 tttttttttt", "{t}", flow=Flow.JUMP),
    _form("bt.movhi", "100101 DDDDD uuuuu", "{D}, {u}"),
    _form("bt.movi", "100110 DDDDD sssss", "{D}, {s}"),
    _form("bt.addi", "100111 DDDDD sssss", "{D}, {s}"),
    # ---- 24-bit bn.* (0xx xxx) ----------------------------------------------
    _form("bn.nop", "000000 -- uuuuuuuuuuuuuuuu", "{u}"),
    _form("bn.movhi", "000001 DDDDD uuuuuuuuuuuuu", "{D}, {u}"),
    # 0x02/0x03: the low bit(s) select the form; the offset field is what is
    # left above them, scaled by the access size.
    _form("bn.lhs", "000010 DDDDD AAAAA ooooooo 0", "{D}, {o}({A})", o=S2),
    _form("bn.lhz", "000010 DDDDD AAAAA ooooooo 1", "{D}, {o}({A})", o=S2),
    _form("bn.sh", "000011 BBBBB AAAAA ooooooo 1", "{o}({A}), {B}", o=S2),
    _form("bn.sw", "000011 BBBBB AAAAA oooooo 00", "{o}({A}), {B}", o=S4),
    _form("bn.lwz", "000011 DDDDD AAAAA oooooo 10", "{D}, {o}({A})", o=S4),
    # 0x04: rD = 0 is bn.pclwz (an extension form, vendor feature 16384).
    _form("bn.lbz", "000100 DDDDD AAAAA oooooooo", "{D}, {o}({A})", D=DST_NZ, o=S),
    _form("bn.pclwz", "000100 00000 AAAAA oooooooo", "{o}({A})", o=S),
    _form("bn.lbs", "000101 DDDDD AAAAA oooooooo", "{D}, {o}({A})", o=S),
    _form("bn.sb", "000110 BBBBB AAAAA oooooooo", "{o}({A}), {B}", o=S),
    _form("bn.addi", "000111 DDDDD AAAAA ssssssss", "{D}, {A}, {s}"),
    # 0x08/0x09: compare-immediate-and-branch (signed 3-bit immediate) and
    # branch-on-flag, selected by the low two bits.
    *_family(
        "001000 AAAAA sss tttttttt",
        "{A}, {s}, {t}",
        [("bn.beqi", "00"), ("bn.bnei", "10")],
        flow=Flow.BRANCH,
    ),
    _form("bn.bf", "001000 tttttttttttttttt 01", "{t}", flow=Flow.BRANCH),
    _form("bn.bnf", "001000 tttttttttttttttt 11", "{t}", flow=Flow.BRANCH),
    *_family(
        "001001 AAAAA sss tttttttt",
        "{A}, {s}, {t}",
        [("bn.blesi", "00"), ("bn.bleui", "01"), ("bn.bgtsi", "10"), ("bn.bgtui", "11")],
        flow=Flow.BRANCH,
    ),
    _form("bn.jal", "001010 tttttttttttttttttt", "{t}", flow=Flow.CALL),
    _form("bn.j", "001011 tttttttttttttttttt", "{t}", flow=Flow.JUMP),
    # 0x0C/0x0D: load/store multiple (an extension form, vendor feature 32).
    _form(
        "bn.mlwz",
        "001100 DDDDD AAAAA oooooo cc",
        "{D}, {o}({A}), {c}",
        o=U4,
        c=U,
        writes=lambda v: range(v["D"], min(32, v["D"] + MULTI_COUNT[v["c"]])),
    ),
    _form("bn.msw", "001101 BBBBB AAAAA oooooo cc", "{o}({A}), {B}, {c}", o=U4, c=U),
    *_family(
        "010000 DDDDD AAAAA BBBBB",
        "{D}, {A}, {B}",
        [
            ("bn.div", "000"),
            ("bn.divu", "001"),
            ("bn.mulu", "010"),
            ("bn.mul", "011"),
            ("bn.add", "100"),
            ("bn.sub", "101"),
            ("bn.subb", "110"),
            ("bn.addc", "111"),
        ],
    ),
    *_family(
        "010001 DDDDD AAAAA BBBBB",
        "{D}, {A}, {B}",
        [
            ("bn.flb", "000"),
            ("bn.and", "100"),
            ("bn.or", "101"),
            ("bn.xor", "110"),
            ("bn.nand", "111"),
        ],
    ),
    # 0x12: conditional moves on the flag; either source may be a signed imm5.
    _form("bn.cmov", "010010 DDDDD AAAAA BBBBB 000", "{D}, {A}, {B}"),
    _form("bn.cmovir", "010010 DDDDD sssss BBBBB 001", "{D}, {s}, {B}"),
    _form("bn.cmovri", "010010 DDDDD AAAAA sssss 010", "{D}, {A}, {s}"),
    _form("bn.cmovii", "010010 DDDDD sssss iiiii 011", "{D}, {s}, {i}", i=S),
    *_family(
        "010011 DDDDD AAAAA uuuuu",
        "{D}, {A}, {u}",
        [("bn.slli", "000"), ("bn.srli", "001"), ("bn.srai", "010"), ("bn.rori", "011")],
    ),
    *_family(
        "010011 DDDDD AAAAA BBBBB",
        "{D}, {A}, {B}",
        [("bn.sll", "100"), ("bn.srl", "101"), ("bn.sra", "110"), ("bn.ror", "111")],
    ),
    _form("bn.ori", "010100 DDDDD AAAAA uuuuuuuu", "{D}, {A}, {u}"),
    _form("bn.andi", "010101 DDDDD AAAAA uuuuuuuu", "{D}, {A}, {u}"),
    _form("bn.xori", "010110 DDDDD AAAAA ssssssss", "{D}, {A}, {s}"),
    # 0x17: set-flag compares (bit 0 = 1) and extend/count ops (bit 0 = 0).
    *_family(
        "010111 AAAAA ssssssss",
        "{A}, {s}",
        [
            ("bn.sfeqi", "0000 1"),
            ("bn.sfnei", "0100 1"),
            ("bn.sflesi", "1000 1"),
            ("bn.sfgtsi", "1100 1"),
            ("bn.sfleui", "1001 1"),
            ("bn.sfgtui", "1101 1"),
        ],
    ),
    *_family(
        "010111 AAAAA BBBBB ---",
        "{A}, {B}",
        [
            ("bn.sfeq", "0010 1"),
            ("bn.sfne", "0110 1"),
            ("bn.sfles", "1010 1"),
            ("bn.sfgts", "1110 1"),
            ("bn.sfleu", "1011 1"),
            ("bn.sfgtu", "1111 1"),
        ],
    ),
    *_family(
        "010111 DDDDD AAAAA ---",
        "{D}, {A}",
        [
            ("bn.extbz", "0000 0"),
            ("bn.extbs", "0001 0"),
            ("bn.exthz", "0010 0"),
            ("bn.exths", "0011 0"),
            ("bn.ff1", "0100 0"),
            ("bn.fl1", "0110 0"),
            ("bn.clz", "0111 0"),
        ],
    ),
    # ---- 32-bit bg.* (101/110/111 xxx) ---------------------------------------
    # 0x30: bit 0 = 0 is a set-flag compare with a signed imm16 at [20:5];
    # bit 0 = 1 is movhi / pc-offset / SPR moves.
    *_family(
        "110000 AAAAA ssssssssssssssss -",
        "{A}, {s}",
        [
            ("bg.sfeqi", "000 0"),
            ("bg.sfnei", "010 0"),
            ("bg.sflesi", "100 0"),
            ("bg.sfleui", "101 0"),
            ("bg.sfgtsi", "110 0"),
            ("bg.sfgtui", "111 0"),
        ],
    ),
    _form("bg.movhi", "110000 DDDDD uuuuuuuuuuuuuuuu - 000 1", "{D}, {u}"),
    # Extension forms (vendor feature 16384).
    _form("bg.getpcofs", "110000 DDDDD ssssssssssssssss 0 001 1", "{D}, {s}"),
    _form("bg.addpcofs", "110000 DDDDD ssssssssssssssss 1 001 1", "{D}, {s}"),
    _form("bg.mtspr1", "110000 BBBBB uuuuuuuuuuuuuuuu - 010 1", "{B}, {u}"),
    _form("bg.mfspr1", "110000 DDDDD uuuuuuuuuuuuuuuu - 011 1", "{D}, {u}"),
    _form("bg.mtspr", "110000 BBBBB AAAAA uuuuuuuuuuuu 110 1", "{A}, {B}, {u}"),
    _form("bg.mfspr", "110000 DDDDD AAAAA uuuuuuuuuuuu 111 1", "{D}, {A}, {u}"),
    _form("bg.andi", "110001 DDDDD AAAAA uuuuuuuuuuuuuuuu", "{D}, {A}, {u}"),
    _form("bg.ori", "110010 DDDDD AAAAA uuuuuuuuuuuuuuuu", "{D}, {A}, {u}"),
    _form("bg.muli", "110011 DDDDD AAAAA ssssssssssssssss", "{D}, {A}, {s}"),
    # 0x34/0x35: compare-and-branch, condition in bits [2:0]; 0x35 sub 3/7 are
    # branch-on-flag with a 23-bit displacement and no registers.
    *_family(
        "110100 AAAAA sssss ttttttttttttt",
        "{A}, {s}, {t}",
        [
            ("bg.blesi", "000"),
            ("bg.bleui", "001"),
            ("bg.beqi", "010"),
            ("bg.bgtsi", "100"),
            ("bg.bgtui", "101"),
            ("bg.bnei", "110"),
        ],
        flow=Flow.BRANCH,
    ),
    *_family(
        "110101 AAAAA BBBBB ttttttttttttt",
        "{A}, {B}, {t}",
        [
            ("bg.bles", "000"),
            ("bg.bleu", "001"),
            ("bg.beq", "010"),
            ("bg.bgts", "100"),
            ("bg.bgtu", "101"),
            ("bg.bne", "110"),
        ],
        flow=Flow.BRANCH,
    ),
    _form("bg.bf", "110101 ttttttttttttttttttttttt 011", "{t}", flow=Flow.BRANCH),
    _form("bg.bnf", "110101 ttttttttttttttttttttttt 111", "{t}", flow=Flow.BRANCH),
    _form("bg.xori", "110110 DDDDD AAAAA ssssssssssssssss", "{D}, {A}, {s}"),
    _form("bg.addic", "110111 DDDDD AAAAA ssssssssssssssss", "{D}, {A}, {s}"),
    # 0x39 (not 0x38): the 32-bit call and jump.
    _form("bg.jal", "111001 ttttttttttttttttttttttttt 0", "{t}", flow=Flow.CALL),
    _form("bg.j", "111001 ttttttttttttttttttttttttt 1", "{t}", flow=Flow.JUMP),
    _form("bg.lhs", "111010 DDDDD AAAAA ooooooooooooooo 0", "{D}, {o}({A})", o=S2),
    _form("bg.lhz", "111010 DDDDD AAAAA ooooooooooooooo 1", "{D}, {o}({A})", o=S2),
    _form("bg.sh", "111011 BBBBB AAAAA ooooooooooooooo 1", "{o}({A}), {B}", o=S2),
    _form("bg.sw", "111011 BBBBB AAAAA oooooooooooooo 00", "{o}({A}), {B}", o=S4),
    _form("bg.lwz", "111011 DDDDD AAAAA oooooooooooooo 10", "{D}, {o}({A})", o=S4),
    # 0x3C: rD = 0 is bg.pclwz.
    _form("bg.lbz", "111100 DDDDD AAAAA oooooooooooooooo", "{D}, {o}({A})", D=DST_NZ, o=S),
    _form("bg.pclwz", "111100 00000 AAAAA oooooooooooooooo", "{o}({A})", o=S),
    # 0x3D: rD = 0 is a cache op, selected by the low four bits.
    _form("bg.lbs", "111101 DDDDD AAAAA oooooooooooooooo", "{D}, {o}({A})", D=DST_NZ, o=S),
    *_family(
        "111101 00000 AAAAA oooooooooo --",
        "{o}({A})",
        [
            ("bg.prefetch", "0001"),
            ("bg.flush", "0010"),
            ("bg.invalidate", "0011"),
            ("bg.flush_invalidate", "0100"),
        ],
        o=S,
    ),
    _form("bg.syncwritebuffer", "111101 00000 ----- ------------ 0101", ""),
    *_family(
        "111101 00000 AAAAA oooooooooo uu",
        "{o}({A}), {u}",
        [("bg.flush_line", "0110"), ("bg.invalidate_line", "0111")],
        o=S,
    ),
    _form("bg.sb", "111110 BBBBB AAAAA oooooooooooooooo", "{o}({A}), {B}", o=S),
    _form("bg.addi", "111111 DDDDD AAAAA ssssssssssssssss", "{D}, {A}, {s}"),
]

ISA = FormTable(FORMS, width_for_first_byte)
