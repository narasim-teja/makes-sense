"""What instructions compute, for the analyses (`aeon.values`, `aeon.memory`).

Two tables: `EVALUATE` says how an instruction computes its destination
register from known values, and `MEMORY` says which instructions load or
store, and how wide. An instruction in neither leaves its destination
unknown. That is always safe: the analyses only ever lose information.

A value is either a `Const` (a number) or a `Frame` (an address relative to
the current function's stack pointer at entry). Frame values make stack
spills traceable: `bn.sw 12(r1), r3` then `bn.lwz r7, 12(r1)` moves r3's
value into r7.

Every rule maps an unknown input to an unknown output, so values only ever
become less known as paths join, and the dataflow in `aeon.values` always
settles.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Const:
    value: int
    wide: bool  # built from a movhi (a 32-bit constant, not a small immediate)


@dataclass(frozen=True)
class Frame:
    offset: int  # address = the function's entry stack pointer + offset


Value = Const | Frame
Get = Callable[[int], Value | None]
Evaluate = Callable[[Mapping[str, int], Get], Value | None]


def _imm(v, get):
    return Const(v["s"] & MASK, False)


def _hi(v, get):
    return Const((v["u"] << 16) & MASK, True)


def _copy(v, get):
    return get(v["A"])


def _offset(a: Value | None, delta: int | None) -> Value | None:
    """a + delta, where a may be a number or a frame address."""
    if delta is None:
        return None
    if isinstance(a, Const):
        return Const((a.value + delta) & MASK, a.wide)
    if isinstance(a, Frame):
        return Frame(a.offset + delta)
    return None


def _number(x: Value | None) -> int | None:
    return x.value if isinstance(x, Const) else None


def _arith(
    src: str, op: Callable[[int, int], int], imm: str | None = None, other: str | None = None
) -> Evaluate:
    """rD = src op (immediate `imm` | register `other`), on numbers only."""

    def ev(v, get):
        a = get(v[src])
        b = Const(v[imm], False) if imm is not None else get(v[other])
        if not (isinstance(a, Const) and isinstance(b, Const)):
            return None
        return Const(op(a.value, b.value) & MASK, a.wide or (b.wide if other else False))

    return ev


def _add(src: str, imm: str | None = None, other: str | None = None, sign: int = 1) -> Evaluate:
    """rD = src + immediate / register; a frame address plus a number stays one."""

    def ev(v, get):
        a = get(v[src])
        if imm is not None:
            return _offset(a, sign * v[imm])
        b = get(v[other])
        if sign == 1 and isinstance(a, Const) and isinstance(b, Frame):
            return _offset(b, a.value)  # addition commutes
        delta = _number(b)
        return _offset(a, None if delta is None else sign * delta)

    return ev


def _unary(op: Callable[[int], int]) -> Evaluate:
    """rD = op(rA), on numbers only."""

    def ev(v, get):
        a = get(v["A"])
        return Const(op(a.value) & MASK, False) if isinstance(a, Const) else None

    return ev


def _ff1(x: int) -> int:
    """OpenRISC l.ff1: 1 + index of the lowest set bit, 0 if none."""
    x &= MASK
    return (x & -x).bit_length()


def _fl1(x: int) -> int:
    """OpenRISC l.fl1: 1 + index of the highest set bit, 0 if none."""
    return (x & MASK).bit_length()


_OR, _AND, _XOR = (lambda a, b: a | b), (lambda a, b: a & b), (lambda a, b: a ^ b)
_SLL, _SRL = (lambda a, b: a << b), (lambda a, b: a >> b)
_MUL = lambda a, b: _s32(a) * _s32(b)  # the low 32 bits are the same signed or not


def _divide(signed: bool) -> Evaluate:
    """OpenRISC l.div / l.divu: rD = rA / rB, the quotient truncated toward zero. A zero
    divisor leaves rD unknown (the hardware sets an overflow flag instead)."""

    def ev(v, get):
        a, b = get(v["A"]), get(v["B"])
        if not (isinstance(a, Const) and isinstance(b, Const)) or b.value & MASK == 0:
            return None
        x, y = (_s32(a.value), _s32(b.value)) if signed else (a.value & MASK, b.value & MASK)
        q = abs(x) // abs(y)
        return Const((q if (x < 0) == (y < 0) else -q) & MASK, False)

    return ev


EVALUATE: dict[str, Evaluate] = {
    "bt.movi": _imm,
    "bt.movhi": _hi,
    "bn.movhi": _hi,
    "bg.movhi": _hi,
    "bt.mov": _copy,
    "bt.add": _add("D", other="A"),
    "bt.addi": _add("D", imm="s"),
    "bn.addi": _add("A", imm="s"),
    "bg.addi": _add("A", imm="s"),
    "bn.add": _add("A", other="B"),
    "bn.sub": _add("A", other="B", sign=-1),
    "bn.ori": _arith("A", _OR, imm="u"),
    "bg.ori": _arith("A", _OR, imm="u"),
    "bn.andi": _arith("A", _AND, imm="u"),
    "bg.andi": _arith("A", _AND, imm="u"),
    "bn.xori": _arith("A", _XOR, imm="s"),
    "bg.xori": _arith("A", _XOR, imm="s"),
    "bn.or": _arith("A", _OR, other="B"),
    "bn.and": _arith("A", _AND, other="B"),
    "bn.xor": _arith("A", _XOR, other="B"),
    "bn.nand": _arith("A", lambda a, b: ~(a & b), other="B"),  # nand r, x, x is NOT
    "bn.slli": _arith("A", _SLL, imm="u"),
    "bn.srli": _arith("A", _SRL, imm="u"),
    "bn.srai": _arith("A", lambda a, b: _s32(a) >> b, imm="u"),
    "bn.sll": _arith("A", lambda a, b: a << (b & 31), other="B"),
    "bn.srl": _arith("A", lambda a, b: a >> (b & 31), other="B"),
    "bn.sra": _arith("A", lambda a, b: _s32(a) >> (b & 31), other="B"),
    "bn.extbz": _unary(lambda x: x & 0xFF),
    "bn.extbs": _unary(lambda x: ((x & 0xFF) ^ 0x80) - 0x80),
    "bn.exthz": _unary(lambda x: x & 0xFFFF),
    "bn.exths": _unary(lambda x: ((x & 0xFFFF) ^ 0x8000) - 0x8000),
    "bn.mul": _arith("A", _MUL, other="B"),
    "bn.mulu": _arith("A", _MUL, other="B"),  # the same low 32 bits as bn.mul
    "bg.muli": _arith("A", _MUL, imm="s"),
    "bn.div": _divide(signed=True),
    "bn.divu": _divide(signed=False),
    "bn.ff1": _unary(_ff1),
    "bn.fl1": _unary(_fl1),
}


@dataclass(frozen=True)
class Kind:
    """A load or store: base register `A`, offset `o`, data register `B`
    (store) or destination `D` (load)."""

    store: bool
    width: int  # bytes
    signed: bool = False


MEMORY: dict[str, Kind] = {
    "bn.sb": Kind(True, 1),
    "bg.sb": Kind(True, 1),
    "bn.sh": Kind(True, 2),
    "bg.sh": Kind(True, 2),
    "bn.sw": Kind(True, 4),
    "bg.sw": Kind(True, 4),
    "bn.lbz": Kind(False, 1),
    "bg.lbz": Kind(False, 1),
    "bn.lbs": Kind(False, 1, True),
    "bg.lbs": Kind(False, 1, True),
    "bn.lhz": Kind(False, 2),
    "bg.lhz": Kind(False, 2),
    "bn.lhs": Kind(False, 2, True),
    "bg.lhs": Kind(False, 2, True),
    "bn.lwz": Kind(False, 4),
    "bg.lwz": Kind(False, 4),
}


# Cache maintenance: no effect on any register or on what memory holds.
CACHE_MAINTENANCE = frozenset(
    {
        "bg.prefetch",
        "bg.flush",
        "bg.invalidate",
        "bg.flush_invalidate",
        "bg.syncwritebuffer",
        "bg.flush_line",
        "bg.invalidate_line",
    }
)


# ---- conditions ------------------------------------------------------------------
# Compare-and-branch forms, set-flag compares, and flag-driven moves. A
# relation compares two 32-bit values; `None` means "not decidable here".


def _s32(x: int) -> int:
    x &= MASK
    return x - (1 << 32) if x & (1 << 31) else x


RELATIONS: dict[str, Callable[[int, int], bool]] = {
    "eq": lambda a, b: a & MASK == b & MASK,
    "ne": lambda a, b: a & MASK != b & MASK,
    "les": lambda a, b: _s32(a) <= _s32(b),
    "gts": lambda a, b: _s32(a) > _s32(b),
    "leu": lambda a, b: a & MASK <= b & MASK,
    "gtu": lambda a, b: a & MASK > b & MASK,
}


@dataclass(frozen=True)
class Compare:
    relation: str
    rhs: str  # operand letter: an immediate ("s") or a register ("B")
    imm: bool


def _cmp(relation: str, imm: bool) -> Compare:
    return Compare(relation, "s" if imm else "B", imm)


def decide(c: Compare, v: Mapping[str, int], get: Get) -> bool | None:
    """Whether `A relation rhs` holds, if both sides are known numbers."""
    a = _number(get(v["A"]))
    b = v[c.rhs] if c.imm else _number(get(v[c.rhs]))
    return None if a is None or b is None else RELATIONS[c.relation](a, b)


# Branches taken when the comparison holds.
_ALL = ("eq", "ne", "les", "leu", "gts", "gtu")
BRANCH_IF: dict[str, Compare] = {
    **{f"bn.b{r}i": _cmp(r, True) for r in _ALL},
    **{f"bg.b{r}i": _cmp(r, True) for r in _ALL},
    **{f"bg.b{r}": _cmp(r, False) for r in _ALL},
}
# Branches on the flag: mnemonic -> branch when the flag equals this.
BRANCH_ON_FLAG = {"bn.bf": True, "bn.bnf": False, "bg.bf": True, "bg.bnf": False}
# Set-flag compares: F = A relation rhs.
SET_FLAG: dict[str, Compare] = {
    **{f"bn.sf{r}i": _cmp(r, True) for r in _ALL},
    **{f"bn.sf{r}": _cmp(r, False) for r in _ALL},
    **{f"bg.sf{r}i": _cmp(r, True) for r in _ALL},
}


def writes_flag(mnemonic: str) -> bool:
    """Every set-flag compare (OpenRISC's `sf` naming, including forms not in
    SET_FLAG) and SPR moves, which can write the status register."""
    op = mnemonic.split(".", 1)[1]
    return op.startswith(("sf", "mtspr"))


# Conditional moves: rD = flag ? first : second (operand letters).
SELECT = {
    "bn.cmov": ("A", "B"),
    "bn.cmovir": ("s", "B"),
    "bn.cmovri": ("A", "s"),
    "bn.cmovii": ("s", "i"),
}
IMMEDIATE_LETTERS = frozenset({"s", "i"})


def select(mnemonic: str, v: Mapping[str, int], get: Get, flag: bool | None) -> Value | None:
    """rD of a conditional move: known when the flag is, or when both choices agree."""
    first, second = SELECT[mnemonic]

    def operand(letter: str) -> Value | None:
        return Const(v[letter] & MASK, False) if letter in IMMEDIATE_LETTERS else get(v[letter])

    a, b = operand(first), operand(second)
    if flag is None:
        return a if a == b else None
    return a if flag else b
