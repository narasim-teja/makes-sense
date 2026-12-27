"""C for the AEON R2, through GCC's OpenRISC 1000 backend: its assembly, translated.

The AEON R2 is an OpenRISC 1000 derivative (`aeon.isa`): the same 32 registers, the same
set-flag compares and flag branches, the same arithmetic and loads, with its own encodings
and no branch delay slots. So C is compiled with `or1k-elf-gcc -S` (`aeon.gcc`) and the
assembly it prints is translated here, one instruction at a time, into AEON assembly for
`aeon.assemble`. What differs, and how each difference is handled:

- **Delay slots.** OpenRISC runs the instruction after a jump or branch before the target;
  AEON has no slot. The slot's instruction moves above an unconditional jump, call or
  return (refused if it writes the register a jump goes through, or touches the link
  register around a call). Above a conditional branch it moves only if it leaves the flag
  alone. A set-flag compare in a branch's slot stays after the branch, and the taken path
  goes through a trampoline that runs it and then jumps on.
- **Compares AEON lacks.** It has no less-than or greater-or-equal set-flag forms:
  `a < b` is `b > a`, `a >= b` is `b <= a`, and an immediate bound moves by one.
- **Byte order.** AEON loads data little-endian (the M27f's firmware data is); OpenRISC is
  big-endian. Data directives are written out little-endian, so every typed constant loads
  right. What cannot be fixed here is code that reads memory at another width than it was
  written: punning in the C, or GCC narrowing a word load to a byte at its big-endian
  offset. The C must not pun, `aeon.gcc.FLAGS` turns off store merging, and tests run the
  code on a memory that refuses mixed-width reads (`aeon.harness.Memory`).
- **Forms.** Each instruction takes the shortest AEON form its operands fit. An operand
  that names a symbol (`hi`, `ha`, `lo`) takes the 32-bit form, so every instruction's
  address is known before any symbol's value is.

Sections: `.text*` is code; `.rodata*` follows it in the same flash; `.bss*` and
`.comm`/`.lcomm` are RAM in the range the caller gives, between the symbols `__bss_start` and
`__bss_end`; nothing zeroes it but the program itself (RAM keeps its contents across a reset).
Initialised writable data is refused: nothing would copy it to RAM. Anything not
understood is refused, never skipped.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .abi import LINK
from .assembler import assemble, encode
from .encoding import AsmError
from .isa import ISA
from .semantics import MASK

# The translator's own register, for a compare bound no AEON immediate can hold. GCC's
# OpenRISC backend keeps r10 for the thread pointer and never allocates it (checked under
# heavy register pressure); there are no threads here, and an instruction that names r10 is refused, so nothing the C keeps lives in it.
SCRATCH = 10


class TranslateError(Exception):
    """Assembly this translator does not handle, with its file and line."""


# ---- parsing -------------------------------------------------------------------------


@dataclass
class Ins:
    mnemonic: str
    ops: list[str]
    where: str  # "file:line", for errors


@dataclass
class Label:
    name: str
    function: bool = False  # a function's entry (not a local .L label)


@dataclass
class Data:
    """`size` bytes: `raw` if given, else the value of `expr` (a number, or a symbol with an
    optional +/- offset), little-endian."""

    size: int
    expr: str = "0"
    raw: bytes | None = None


@dataclass
class Align:
    to: int


Item = Ins | Label | Data | Align


@dataclass
class Unit:
    """One translation unit: its three sections and the names it makes global."""

    name: str
    text: list[Item] = field(default_factory=list)
    rodata: list[Item] = field(default_factory=list)
    bss: list[Item] = field(default_factory=list)
    globals: set[str] = field(default_factory=set)
    aliases: dict[str, str] = field(default_factory=dict)  # .set name, other: the same address


_IGNORED = {".file", ".ident", ".type", ".size", ".local", ".hidden", ".cfi_sections"}
_LABEL = re.compile(r"([A-Za-z_.$][\w.$]*):\s*")
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"')
_ESCAPES = {"n": 10, "t": 9, "r": 13, "\\": 92, '"': 34, "a": 7, "b": 8, "f": 12, "v": 11}


def _split_ops(text: str) -> list[str]:
    """Operands split at the commas outside parentheses."""
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        depth += (ch == "(") - (ch == ")")
        cur += ch
    return [*out, cur.strip()] if cur.strip() else out


def _unescape(s: str, where: str) -> bytes:
    out, i = bytearray(), 0
    while i < len(s):
        if s[i] != "\\":
            out += s[i].encode("latin-1")
            i += 1
            continue
        n = s[i + 1]
        if n in "01234567":
            j = i + 1
            while j < min(len(s), i + 4) and s[j] in "01234567":
                j += 1
            out.append(int(s[i + 1 : j], 8) & 0xFF)
            i = j
        elif n in _ESCAPES:
            out.append(_ESCAPES[n])
            i += 2
        else:
            raise TranslateError(f"{where}: string escape \\{n}")
    return bytes(out)


def _uncomment(raw: str) -> str:
    """The line without its comment: a # outside any quoted string starts one (GCC writes # inside
    .ascii strings as a plain byte, 35)."""
    quoted = escaped = False
    for i, ch in enumerate(raw):
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
            continue
        if ch == '"':
            quoted = True
        elif ch == "#":
            return raw[:i]
    return raw


def parse(source: str, name: str) -> Unit:
    """One file of GCC OpenRISC assembly."""
    unit = Unit(name)
    section = unit.text
    for lineno, raw in enumerate(source.splitlines(), 1):
        where = f"{name}:{lineno}"
        line = _uncomment(raw).strip()
        while m := _LABEL.match(line):
            section.append(Label(m.group(1)))
            line = line[m.end() :]
        if not line:
            continue
        word, _, rest = line.replace("\t", " ").partition(" ")
        rest = rest.strip()
        if not word.startswith("."):
            section.append(Ins(word, _split_ops(rest), where))
        elif word in _IGNORED:
            continue
        elif word == ".set":
            sym, expr = _split_ops(rest)
            if re.fullmatch(r"\.\s*(\+\s*0)?", expr):
                section.append(Label(sym))
            elif m := re.fullmatch(r"([A-Za-z_.$][\w.$]*)\s*(\+\s*0)?", expr):
                unit.aliases[sym] = m.group(1)  # GCC folds identical constants into one
            else:
                raise TranslateError(f"{where}: .set {sym} to {expr!r}")
        elif word in (".global", ".globl"):
            unit.globals.update(x.strip() for x in rest.split(","))
        elif word in (".section", ".text", ".data", ".bss"):
            kind = rest.split(",")[0].strip() if word == ".section" else word
            if kind.startswith(".text"):
                section = unit.text
            elif kind.startswith(".rodata"):
                section = unit.rodata
            elif kind.startswith((".bss", ".sbss")):
                section = unit.bss
            elif kind.startswith((".data", ".sdata")):
                raise TranslateError(
                    f"{where}: initialised writable data ({kind}): make it const, "
                    "or set it at run time"
                )
            else:
                raise TranslateError(f"{where}: section {kind}")
        elif word in (".align", ".balign", ".p2align"):
            n = int(_split_ops(rest)[0], 0)
            section.append(Align(1 << n if word == ".p2align" else n))
        elif word in (".long", ".4byte", ".word", ".int"):
            section += [Data(4, x) for x in _split_ops(rest)]
        elif word in (".short", ".2byte", ".half", ".hword"):
            section += [Data(2, x) for x in _split_ops(rest)]
        elif word == ".byte":
            section += [Data(1, x) for x in _split_ops(rest)]
        elif word in (".zero", ".skip", ".space"):
            n = int(_split_ops(rest)[0], 0)
            section.append(Data(n, raw=bytes(n)))
        elif word in (".string", ".asciz", ".ascii"):
            if _STRING.sub("", rest).replace(",", "").strip():
                raise TranslateError(f"{where}: {word} {rest!r} is not a list of strings")
            for s in _STRING.findall(rest):
                b = _unescape(s, where) + (b"" if word == ".ascii" else b"\0")
                section.append(Data(len(b), raw=b))
        elif word in (".comm", ".lcomm"):
            sym, size, *align = _split_ops(rest)
            n = int(size, 0)
            unit.bss += [Align(int(align[0], 0) if align else 4), Label(sym), Data(n, raw=bytes(n))]
            if word == ".comm":
                unit.globals.add(sym)
        else:
            raise TranslateError(f"{where}: directive {word}")
    return unit


# ---- operands --------------------------------------------------------------------------

_REG = re.compile(r"r(\d+)$")
_RELOC = re.compile(r"(hi|ha|lo)\((.+)\)$")
_MEM = re.compile(r"(.*)\((r\d+)\)$")
_EXPR = re.compile(r"([A-Za-z_.$][\w.$]*)?\s*(?:([+-])\s*(\w+))?$")


def _reg(op: str, where: str) -> int:
    m = _REG.match(op)
    if not m or int(m.group(1)) > 31:
        raise TranslateError(f"{where}: {op!r} is not a register")
    return int(m.group(1))


def _literal(op: str) -> int | None:
    try:
        return int(op, 0)
    except ValueError:
        return None


def _sext16(x: int) -> int:
    return ((x & 0xFFFF) ^ 0x8000) - 0x8000


def resolve(expr: str, symbols: dict[str, int], where: str = "") -> int:
    """A number, a symbol, or a symbol plus or minus a number."""
    if (n := _literal(expr)) is not None:
        return n
    m = _EXPR.match(expr.strip())
    if not m or not m.group(1):
        raise TranslateError(f"{where}: expression {expr!r}")
    if m.group(1) not in symbols:
        raise TranslateError(f"{where}: undefined symbol {m.group(1)}")
    off = int(m.group(3), 0) if m.group(3) else 0
    return symbols[m.group(1)] + (-off if m.group(2) == "-" else off)


@dataclass
class Imm:
    """An immediate operand: a number now, or a relocation of a symbol resolved later."""

    value: int | None  # known now
    reloc: str = ""  # hi, ha or lo
    expr: str = ""

    def now(self, signed: bool) -> int | None:
        """Its value if it names no symbol."""
        if self.value is not None:
            return self.value
        return self.get({}, signed, "") if _literal(self.expr) is not None else None

    def get(self, symbols: dict[str, int], signed: bool, where: str) -> int:
        if self.value is not None:
            return self.value
        v = resolve(self.expr, symbols, where) & MASK
        if self.reloc == "hi":
            return v >> 16
        if self.reloc == "ha":
            return ((v + 0x8000) >> 16) & 0xFFFF
        return _sext16(v) if signed else v & 0xFFFF


def _imm(op: str, mangle: Callable[[str], str], where: str) -> Imm:
    if (n := _literal(op)) is not None:
        return Imm(n)
    m = _RELOC.match(op)
    if not m:
        raise TranslateError(f"{where}: immediate {op!r}")
    inner = m.group(2).strip()
    if (n := _literal(inner)) is not None:
        return Imm(None, m.group(1), str(n))
    sym = _EXPR.match(inner)
    if not sym or not sym.group(1):
        raise TranslateError(f"{where}: relocation {op!r}")
    return Imm(None, m.group(1), mangle(sym.group(1)) + inner[sym.end(1) :])


# ---- translation -------------------------------------------------------------------------


@dataclass
class Op:
    """One AEON instruction: its form is fixed; its operand text may wait for symbols."""

    mnemonic: str
    text: Callable[[dict[str, int]], str]
    where: str

    @property
    def width(self) -> int:
        return ISA.form(self.mnemonic).width


def _fixed(mnemonic: str, text: str, where: str) -> Op:
    return Op(mnemonic, lambda _s: text, where)


def _shortest(candidates: list[tuple[str, str]], where: str) -> Op:
    """The first candidate (shortest first) whose operands its form can encode."""
    for mnemonic, text in candidates:
        try:
            encode(mnemonic, text)
        except AsmError:
            continue
        return _fixed(mnemonic, text, where)
    raise TranslateError(f"{where}: no form fits {candidates[-1]}")


def _deferred(mnemonic: str, make: Callable[[dict[str, int]], str], where: str) -> Op:
    return Op(mnemonic, make, where)


_ALU = {  # three registers: OpenRISC -> AEON
    "l.add": "bn.add",
    "l.sub": "bn.sub",
    "l.and": "bn.and",
    "l.or": "bn.or",
    "l.xor": "bn.xor",
    "l.mul": "bn.mul",
    "l.mulu": "bn.mulu",
    "l.div": "bn.div",
    "l.divu": "bn.divu",
    "l.sll": "bn.sll",
    "l.srl": "bn.srl",
    "l.sra": "bn.sra",
}
_UNARY = {f"l.{x}": f"bn.{x}" for x in ("extbs", "extbz", "exths", "exthz", "ff1", "fl1")}
_SHIFT_IMM = {f"l.{x}": f"bn.{x}" for x in ("slli", "srli", "srai")}
_IMM = {  # register, register, immediate: (short form, long form, signed immediate)
    "l.addi": ("bn.addi", "bg.addi", True),
    "l.ori": ("bn.ori", "bg.ori", False),
    "l.andi": ("bn.andi", "bg.andi", False),
    "l.xori": ("bn.xori", "bg.xori", True),
    "l.muli": (None, "bg.muli", True),
}
_LOADS = {f"l.{x}": x for x in ("lwz", "lhz", "lhs", "lbz", "lbs")}
_STORES = {f"l.{x}": x for x in ("sw", "sh", "sb")}
# Set-flag compares of two registers: (AEON relation, operands swapped).
_SF = {
    "l.sfeq": ("eq", False),
    "l.sfne": ("ne", False),
    "l.sfgts": ("gts", False),
    "l.sfles": ("les", False),
    "l.sfgtu": ("gtu", False),
    "l.sfleu": ("leu", False),
    "l.sflts": ("gts", True),
    "l.sfges": ("les", True),
    "l.sfltu": ("gtu", True),
    "l.sfgeu": ("leu", True),
}
# Against an immediate: (AEON relation, how far the bound moves).
_SFI = {
    "l.sfeqi": ("eq", 0),
    "l.sfnei": ("ne", 0),
    "l.sfgtsi": ("gts", 0),
    "l.sflesi": ("les", 0),
    "l.sfgtui": ("gtu", 0),
    "l.sfleui": ("leu", 0),
    "l.sfltsi": ("les", -1),
    "l.sfgesi": ("gts", -1),
    "l.sfltui": ("leu", -1),
    "l.sfgeui": ("gtu", -1),
}
ALWAYS, NEVER = ("bn.sfeq", "r0, r0"), ("bn.sfne", "r0, r0")
_BRANCHES = {"l.bf": "bg.bf", "l.bnf": "bg.bnf", "l.j": "bg.j", "l.jal": "bg.jal"}
_REGISTER_JUMPS = {"l.jr": "bt.jr", "l.jalr": "bt.jalr"}
HAS_SLOT = frozenset({*_BRANCHES, *_REGISTER_JUMPS})


def _bound_in_scratch(rel: str, a: int, bound: int, where: str) -> list[Op]:
    """`a rel bound` with the bound built in SCRATCH: for one no 16-bit immediate holds."""
    hi, lo = (bound & MASK) >> 16, bound & 0xFFFF
    return [
        _fixed("bg.movhi", f"r{SCRATCH}, {hi}", where),
        _fixed("bg.ori", f"r{SCRATCH}, r{SCRATCH}, {lo}", where),
        _fixed(f"bn.sf{rel}", f"r{a}, r{SCRATCH}", where),
    ]


def _compare_imm(ins: Ins, mangle, where: str) -> list[Op]:
    rel, shift = _SFI[ins.mnemonic]
    a = _reg(ins.ops[0], where)
    s = _literal(ins.ops[1])
    if s is None:
        raise TranslateError(f"{where}: compare with {ins.ops[1]!r}")
    if shift:
        if rel in ("les", "gts"):  # signed: a < s is a <= s - 1; a >= s is a > s - 1
            if s == -0x8000:
                return _bound_in_scratch(rel, a, s - 1, where)
            s -= 1
        else:  # unsigned, against s sign-extended
            u = s & MASK
            if u == 0:
                return [_fixed(*(NEVER if rel == "leu" else ALWAYS), where)]
            if u == 0xFFFF8000:
                return _bound_in_scratch(rel, a, u - 1, where)
            s = _sext16(u - 1)
    return [_shortest([(f"bn.sf{rel}i", f"r{a}, {s}"), (f"bg.sf{rel}i", f"r{a}, {s}")], where)]


def _memory(ins: Ins, mangle, where: str, store: bool) -> Op:
    kind = (_STORES if store else _LOADS)[ins.mnemonic]
    mem, other = (ins.ops[0], ins.ops[1]) if store else (ins.ops[1], ins.ops[0])
    m = _MEM.match(mem.replace(" ", ""))
    if not m:
        raise TranslateError(f"{where}: memory operand {mem!r}")
    base, r = _reg(m.group(2), where), _reg(other, where)
    off = _imm(m.group(1) or "0", mangle, where)

    def text(o: int) -> str:
        return f"{o}(r{base}), r{r}" if store else f"r{r}, {o}(r{base})"

    if (o := off.now(signed=True)) is not None:
        return _shortest([(f"bn.{kind}", text(o)), (f"bg.{kind}", text(o))], where)
    return _deferred(f"bg.{kind}", lambda s: text(off.get(s, True, where)), where)


def translate(ins: Ins, mangle: Callable[[str], str]) -> list[Op]:
    """One OpenRISC instruction outside a delay slot as AEON instructions (one, none for a
    nop, three for a compare whose bound goes through SCRATCH). `mangle` names a symbol as
    the program knows it."""
    if any(re.search(rf"\br{SCRATCH}\b", op) for op in ins.ops):
        raise TranslateError(f"{ins.where}: r{SCRATCH} is the translator's own register")
    if ins.mnemonic == "l.nop":
        return []
    if ins.mnemonic in _SFI:
        return _compare_imm(ins, mangle, ins.where)
    return [_one(ins, mangle)]


def _one(ins: Ins, mangle: Callable[[str], str]) -> Op:
    m, ops, where = ins.mnemonic, ins.ops, ins.where
    if m in _ALU:
        d, a, b = (_reg(x, where) for x in ops)
        cands = []
        if m == "l.or" and d and (a == b or b == 0):
            cands.append(("bt.mov", f"r{d}, r{a}"))
        if m == "l.add" and d and d in (a, b):
            cands.append(("bt.add", f"r{d}, r{b if d == a else a}"))
        return _shortest([*cands, (_ALU[m], f"r{d}, r{a}, r{b}")], where)
    if m in _UNARY:
        d, a = (_reg(x, where) for x in ops)
        return _fixed(_UNARY[m], f"r{d}, r{a}", where)
    if m in _SHIFT_IMM:
        d, a = (_reg(x, where) for x in ops[:2])
        return _shortest([(_SHIFT_IMM[m], f"r{d}, r{a}, {int(ops[2], 0)}")], where)
    if m in _IMM:
        short, long, signed = _IMM[m]
        d, a = (_reg(x, where) for x in ops[:2])
        imm = _imm(ops[2], mangle, where)
        if (v := imm.now(signed)) is None:
            return _deferred(long, lambda s: f"r{d}, r{a}, {imm.get(s, signed, where)}", where)
        v = v if signed else v & 0xFFFF
        cands = []
        if m == "l.addi" and a == 0:
            cands.append(("bt.movi", f"r{d}, {v}"))
        if m == "l.ori" and a == 0 and v < 16:
            cands.append(("bt.movi", f"r{d}, {v}"))
        if m == "l.addi" and d == a:
            cands.append(("bt.addi", f"r{d}, {v}"))
        if short:
            cands.append((short, f"r{d}, r{a}, {v}"))
        return _shortest([*cands, (long, f"r{d}, r{a}, {v}")], where)
    if m == "l.movhi":
        d = _reg(ops[0], where)
        imm = _imm(ops[1], mangle, where)
        if (v := imm.now(signed=False)) is None:
            return _deferred("bg.movhi", lambda s: f"r{d}, {imm.get(s, False, where)}", where)
        v &= 0xFFFF
        return _shortest([(f"{w}.movhi", f"r{d}, {v}") for w in ("bt", "bn", "bg")], where)
    if m in _LOADS:
        return _memory(ins, mangle, where, store=False)
    if m in _STORES:
        return _memory(ins, mangle, where, store=True)
    if m in _SF:
        rel, swap = _SF[m]
        a, b = (_reg(x, where) for x in ops)
        a, b = (b, a) if swap else (a, b)
        return _fixed(f"bn.sf{rel}", f"r{a}, r{b}", where)
    if m in _BRANCHES:
        return _fixed(_BRANCHES[m], mangle(ops[0]), where)
    if m in _REGISTER_JUMPS:
        return _fixed(_REGISTER_JUMPS[m], f"r{_reg(ops[0], where)}", where)
    if m == "l.mfspr":
        d, a = (_reg(x, where) for x in ops[:2])
        return _fixed("bg.mfspr", f"r{d}, r{a}, {int(ops[2], 0)}", where)
    if m == "l.mtspr":
        a, b = (_reg(x, where) for x in ops[:2])
        return _fixed("bg.mtspr", f"r{a}, r{b}, {int(ops[2], 0)}", where)
    raise TranslateError(f"{where}: no AEON translation for {m}")


def _writes(ins: Ins) -> int | None:
    """The register an instruction writes, if any."""
    m = ins.mnemonic
    if m in _STORES or m in _SF or m in _SFI or m in HAS_SLOT or m in ("l.nop", "l.mtspr"):
        return None
    return _reg(ins.ops[0], ins.where)


def _reads(ins: Ins) -> set[int]:
    regs = {int(r) for op in ins.ops for r in re.findall(r"\br(\d+)\b", op)}
    w = _writes(ins)
    return regs - ({w} if w is not None and ins.ops and _REG.match(ins.ops[0]) else set())


def _with_slots(unit: Unit, mangle, tag: str) -> list[Op | Label]:
    """The unit's text in AEON, each delay slot resolved; a trampoline (named from `tag`,
    unique to the unit) goes after the last instruction of its function."""
    out: list[Op | Label] = []
    tail: list[Op | Label] = []  # this function's trampolines, put after its last instruction
    items = [x for x in unit.text if not isinstance(x, Align)]
    i = 0
    while i < len(items):
        it = items[i]
        if isinstance(it, Label):
            if not it.name.startswith(".L"):
                out += tail
                tail = []
            out.append(Label(mangle(it.name), function=not it.name.startswith(".L")))
            i += 1
            continue
        if isinstance(it, Data):
            raise TranslateError(f"{unit.name}: data in a text section")
        if it.mnemonic not in HAS_SLOT:
            out += translate(it, mangle)
            i += 1
            continue
        if i + 1 >= len(items) or not isinstance(items[i + 1], Ins):
            raise TranslateError(f"{it.where}: {it.mnemonic} without its delay slot")
        slot = items[i + 1]
        if slot.mnemonic in HAS_SLOT:
            raise TranslateError(f"{slot.where}: a jump in a delay slot")
        if slot.mnemonic == "l.mtspr":
            raise TranslateError(f"{slot.where}: l.mtspr in a delay slot")
        (branch,) = translate(it, mangle)
        moved = translate(slot, mangle)
        if it.mnemonic in _REGISTER_JUMPS and _writes(slot) == _reg(it.ops[0], it.where):
            raise TranslateError(f"{slot.where}: the slot writes the register jumped through")
        if it.mnemonic in ("l.jal", "l.jalr") and (_writes(slot) == LINK or LINK in _reads(slot)):
            raise TranslateError(f"{slot.where}: the slot of a call uses the link register")
        if it.mnemonic in ("l.bf", "l.bnf") and slot.mnemonic.startswith("l.sf") and moved:
            label = f"{tag}{i}"
            out += [_fixed(branch.mnemonic, label, it.where), *moved]
            tail += [Label(label), *moved, _fixed("bg.j", mangle(it.ops[0]), it.where)]
        else:
            out += [*moved, branch]
        i += 2
    return out + tail


# ---- linking ---------------------------------------------------------------------------


@dataclass
class Linked:
    """A program placed at `base` in flash (code, then constants) with RAM for its bss."""

    base: int
    image: bytes
    symbols: dict[str, int]
    ends: dict[str, int]  # each function's end: the next function's start, or the code's end
    rodata: int  # where the constants start
    data_widths: dict[int, int]  # each typed constant's address -> its width
    bss: range  # the part of the RAM range the program uses
    listing: str  # the AEON assembly, as assembled

    def __getitem__(self, name: str) -> int:
        return self.symbols[name]


def _place(items: list[Item], at: int, symbols: dict[str, int], mangle) -> int:
    for it in items:
        if isinstance(it, Label):
            symbols[mangle(it.name)] = at
        elif isinstance(it, Align):
            at = -(-at // it.to) * it.to
        elif isinstance(it, Data):
            at += it.size
        else:
            raise TranslateError(f"{it.where}: an instruction in a data section")
    return at


def _bytes(
    items: list[Item], at: int, symbols: dict[str, int], mangle, name: str, widths: dict[int, int]
) -> bytes:
    out = bytearray()
    for it in items:
        if isinstance(it, Align):
            out += bytes(-(-(at + len(out)) // it.to) * it.to - at - len(out))
        elif isinstance(it, Data):
            if it.raw is not None:
                out += it.raw
            else:
                expr = it.expr
                if (m := _EXPR.match(expr.strip())) and m.group(1):
                    expr = mangle(m.group(1)) + expr.strip()[m.end(1) :]
                v = resolve(expr, symbols, name) & ((1 << 8 * it.size) - 1)
                widths[at + len(out)] = it.size
                out += v.to_bytes(it.size, "little")
    return bytes(out)


def link(sources: dict[str, str], base: int, ram: range) -> Linked:
    """Translate and place GCC OpenRISC assembly files (name -> text): code from `base`,
    constants after it (word-aligned), bss in `ram`."""
    units = [parse(text, name) for name, text in sources.items()]

    def mangler(k: int, unit: Unit) -> Callable[[str], str]:
        """A name the unit defines and does not export is its own; any other is global."""
        own = {
            x.name
            for items in (unit.text, unit.rodata, unit.bss)
            for x in items
            if isinstance(x, Label)
        } | set(unit.aliases)
        own -= unit.globals
        return lambda n: f"_u{k}_{n}" if n in own else n

    manglers = [mangler(k, u) for k, u in enumerate(units)]
    code: list[Op | Label] = []
    for k, (u, mg) in enumerate(zip(units, manglers, strict=True)):
        code += _with_slots(u, mg, f"_u{k}_slot")
    symbols: dict[str, int] = {}
    at = base
    for x in code:
        if isinstance(x, Label):
            if x.name in symbols:
                raise TranslateError(f"symbol {x.name} defined twice")
            symbols[x.name] = at
        else:
            at += x.width
    text_end = at
    at = -(-at // 4) * 4
    rodata_at = at
    for u, mg in zip(units, manglers, strict=True):
        at = _place(u.rodata, at, symbols, mg)
    bss_at = ram.start
    for u, mg in zip(units, manglers, strict=True):
        bss_at = _place(u.bss, bss_at, symbols, mg)
    if bss_at > ram.stop:
        raise TranslateError(f"bss needs {bss_at - ram.start} bytes, RAM has {len(ram)}")
    symbols["__bss_start"], symbols["__bss_end"] = ram.start, bss_at
    for u, mg in zip(units, manglers, strict=True):
        for name, other in u.aliases.items():
            if mg(other) not in symbols:
                raise TranslateError(f"{u.name}: .set {name} to {other}, which is not defined")
            symbols[mg(name)] = symbols[mg(other)]
    lines = []
    for x in code:
        if isinstance(x, Label):
            lines.append(f"{x.name}:")
        else:
            lines.append(f"    {x.mnemonic} {x.text(symbols)}")
    listing = "\n".join(lines)
    try:
        machine = assemble(listing, base=base)
    except AsmError as e:
        raise TranslateError(f"assembling the translation: {e}") from e
    if len(machine) != text_end - base:
        raise TranslateError("the assembled code's length is not the one laid out")
    image = machine + bytes(rodata_at - text_end)
    widths: dict[int, int] = {}
    for u, mg in zip(units, manglers, strict=True):
        image += _bytes(u.rodata, base + len(image), symbols, mg, u.name, widths)
    starts = sorted((symbols[x.name], x.name) for x in code if isinstance(x, Label) and x.function)
    ends = {
        n: (starts[k + 1][0] if k + 1 < len(starts) else text_end)
        for k, (_, n) in enumerate(starts)
    }
    return Linked(base, image, symbols, ends, rodata_at, widths, range(ram.start, bss_at), listing)
