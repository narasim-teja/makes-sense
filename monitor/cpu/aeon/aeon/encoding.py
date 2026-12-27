"""How one instruction form maps between machine bits and assembly text.

A `Form` is written once -- a bit pattern and an operand template -- and every
other fact is derived from it: the fixed bits the decoder matches, where each
operand's bits sit, its sign and scale, how it prints, and how the assembler
parses it. The decoder and the assembler both use the same `Form` objects, so
they cannot disagree about any field. A `FormTable` refuses to build if two
forms could match the same word, so every word has at most one meaning.

Pattern notation (ours): one character per bit, most significant first, spaces
ignored. `0`/`1` are fixed bits; `-` is a bit the hardware ignores (decoded as
anything, encoded as 0); a letter is an operand bit, and all bits of one letter
make that operand, most significant first.

Template notation: the operand text with `{X}` where operand X goes, for
example `"{D}, {o}({A})"`. Each pattern letter appears exactly once.
"""

import enum
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass


class AsmError(ValueError):
    """Text that is not a valid encoding of the instruction it names."""


def bits(value: int, hi: int, lo: int) -> int:
    """Unsigned field value[hi:lo] inclusive (hi >= lo), bit 0 = LSB."""
    return (value >> lo) & ((1 << (hi - lo + 1)) - 1)


def sext(value: int, nbits: int) -> int:
    """Sign-extend the low `nbits` of `value`."""
    value &= (1 << nbits) - 1
    return value - (1 << nbits) if value & (1 << (nbits - 1)) else value


class Flow(enum.Enum):
    """What an instruction does to control flow."""

    NONE = "none"
    BRANCH = "branch"  # conditional, pc-relative
    JUMP = "jump"  # unconditional, pc-relative
    CALL = "call"  # pc-relative, links r9
    JUMP_REG = "jump-reg"
    CALL_REG = "call-reg"
    RETURN = "return"  # return from exception
    TRAP = "trap"


_INT = r"-?(?:0[xX][0-9a-fA-F]+|\d+)"
ADDRESS_BITS = 32
ADDRESS_MASK = (1 << ADDRESS_BITS) - 1


# --- operand kinds ---------------------------------------------------------
# Each kind converts between a raw field (`width` bits) and an operand value,
# and between an operand value and its text.


@dataclass(frozen=True)
class Reg:
    """A general register r0..r31. `writes`: the instruction writes it.
    `nonzero`: the encoding with this field 0 belongs to another form."""

    writes: bool = False
    nonzero: bool = False
    token = r"r\d+"

    def accepts(self, raw: int) -> bool:
        return raw != 0 or not self.nonzero

    def value(self, raw: int, width: int, addr: int) -> int:
        return raw

    def raw(self, value: int, width: int, addr: int) -> int:
        if not 0 <= value < (1 << width):
            raise AsmError(f"no register r{value}")
        if value == 0 and self.nonzero:
            raise AsmError("r0 is not encodable here (that encoding is another instruction)")
        return value

    def text(self, value: int) -> str:
        return f"r{value}"

    def parse(self, token: str, labels: Mapping[str, int]) -> int:
        return int(token[1:])


@dataclass(frozen=True)
class Imm:
    """An immediate: the field times `scale`, sign-extended if `signed`.
    Signed values print in decimal, unsigned in hex."""

    signed: bool
    scale: int = 1
    token = _INT

    def accepts(self, raw: int) -> bool:
        return True

    def value(self, raw: int, width: int, addr: int) -> int:
        return (sext(raw, width) if self.signed else raw) * self.scale

    def raw(self, value: int, width: int, addr: int) -> int:
        if value % self.scale:
            raise AsmError(f"{value} is not a multiple of {self.scale}")
        q = value // self.scale
        lo, hi = (
            (-(1 << (width - 1)), (1 << (width - 1)) - 1) if self.signed else (0, (1 << width) - 1)
        )
        if not lo <= q <= hi:
            raise AsmError(f"{value} out of range {lo * self.scale}..{hi * self.scale}")
        return q & ((1 << width) - 1)

    def text(self, value: int) -> str:
        return f"{value}" if self.signed else f"0x{value:x}"

    def parse(self, token: str, labels: Mapping[str, int]) -> int:
        return int(token, 0)


@dataclass(frozen=True)
class Target:
    """A pc-relative target: a signed byte displacement from the address of
    the instruction itself. The operand value is the absolute target."""

    token = rf"{_INT}|[A-Za-z_.][\w.]*"

    def accepts(self, raw: int) -> bool:
        return True

    def value(self, raw: int, width: int, addr: int) -> int:
        return (addr + sext(raw, width)) & ADDRESS_MASK

    def raw(self, value: int, width: int, addr: int) -> int:
        disp = sext(value - addr, ADDRESS_BITS)  # pc arithmetic wraps at 32 bits
        if not -(1 << (width - 1)) <= disp < (1 << (width - 1)):
            raise AsmError(f"target 0x{value:x} is {disp} bytes away; {width} bits cannot reach")
        return disp & ((1 << width) - 1)

    def text(self, value: int) -> str:
        return f"0x{value:x}"

    def parse(self, token: str, labels: Mapping[str, int]) -> int:
        if token in labels:
            return labels[token]
        if re.fullmatch(_INT, token):
            return int(token, 0)
        raise AsmError(f"undefined label {token!r}")


Kind = Reg | Imm | Target


@dataclass(frozen=True)
class Field:
    """One operand's bits: runs of (lowest bit, length), most significant first."""

    letter: str
    kind: Kind
    runs: tuple[tuple[int, int], ...]

    @property
    def width(self) -> int:
        return sum(n for _, n in self.runs)

    @property
    def mask(self) -> int:
        return sum(((1 << n) - 1) << lo for lo, n in self.runs)

    def extract(self, word: int) -> int:
        v = 0
        for lo, n in self.runs:
            v = (v << n) | bits(word, lo + n - 1, lo)
        return v

    def insert(self, raw: int) -> int:
        word = 0
        for lo, n in reversed(self.runs):
            word |= (raw & ((1 << n) - 1)) << lo
            raw >>= n
        return word


def _template_regex(template: str, fields: Mapping[str, Field]) -> re.Pattern[str]:
    out = [r"^\s*"]
    for i, part in enumerate(re.split(r"\{(\w)\}", template)):
        if i % 2:
            out.append(f"(?P<{part}>{fields[part].kind.token})")
        else:
            out.extend(r"\s*" if c == " " else rf"\s*{re.escape(c)}\s*" for c in part)
    out.append(r"\s*$")
    return re.compile("".join(out))


Writes = Callable[[Mapping[str, int]], Iterable[int]]


class Form:
    """One instruction form. See the module docstring for the notation."""

    def __init__(
        self,
        mnemonic: str,
        pattern: str,
        template: str,
        kinds: Mapping[str, Kind],
        flow: Flow = Flow.NONE,
        writes: Writes | None = None,
    ):
        self.mnemonic, self.template, self.flow = mnemonic, template, flow
        p = pattern.replace(" ", "")
        if len(p) not in (16, 24, 32):
            raise ValueError(f"{mnemonic}: pattern is {len(p)} bits")
        self.width = len(p) // 8
        self.mask = self.fixed = 0
        positions: dict[str, list[int]] = {}
        for i, c in enumerate(p):
            bit = len(p) - 1 - i
            if c in "01":
                self.mask |= 1 << bit
                self.fixed |= int(c) << bit
            elif c != "-":
                positions.setdefault(c, []).append(bit)
        if set(positions) != set(kinds):
            raise ValueError(
                f"{mnemonic}: pattern fields {sorted(positions)} != kinds {sorted(kinds)}"
            )
        if sorted(re.findall(r"\{(\w)\}", template)) != sorted(positions):
            raise ValueError(f"{mnemonic}: template {template!r} must name each field once")
        self.fields = {c: Field(c, kinds[c], _runs(bs)) for c, bs in positions.items()}
        self._regex = _template_regex(template, self.fields)
        self._writes = writes

    def __repr__(self) -> str:
        return f"Form({self.mnemonic})"

    @property
    def opcode(self) -> int:
        """The top six bits (byte 0 >> 2), which every form fixes."""
        return self.fixed >> (self.width * 8 - 6)

    # -- bits <-> values ----------------------------------------------------
    def decode(self, word: int, addr: int) -> dict[str, int] | None:
        """Operand values if `word` is this form, else None."""
        if word & self.mask != self.fixed:
            return None
        values = {}
        for c, f in self.fields.items():
            raw = f.extract(word)
            if not f.kind.accepts(raw):
                return None
            values[c] = f.kind.value(raw, f.width, addr)
        return values

    def encode(self, values: Mapping[str, int], addr: int) -> int:
        word = self.fixed
        for c, f in self.fields.items():
            word |= f.insert(f.kind.raw(values[c], f.width, addr))
        return word

    # -- values <-> text ----------------------------------------------------
    def format(self, values: Mapping[str, int]) -> str:
        return self.template.format(**{c: f.kind.text(values[c]) for c, f in self.fields.items()})

    def parse(self, text: str, labels: Mapping[str, int]) -> dict[str, int]:
        m = self._regex.match(text)
        if not m:
            raise AsmError(f"{self.mnemonic}: expected operands {self.template!r}, got {text!r}")
        return {c: f.kind.parse(m.group(c), labels) for c, f in self.fields.items()}

    # -- what it touches ----------------------------------------------------
    def targets(self, values: Mapping[str, int]) -> tuple[int, ...]:
        """Absolute pc-relative targets."""
        return tuple(values[c] for c, f in self.fields.items() if isinstance(f.kind, Target))

    def written(self, values: Mapping[str, int]) -> tuple[int, ...]:
        """Registers this instruction writes."""
        if self._writes is not None:
            return tuple(self._writes(values))
        return tuple(
            values[c] for c, f in self.fields.items() if isinstance(f.kind, Reg) and f.kind.writes
        )


def _runs(positions: list[int]) -> tuple[tuple[int, int], ...]:
    """Contiguous runs of bit positions (given most significant first)."""
    runs: list[list[int]] = []
    for b in positions:
        if runs and runs[-1][0] - 1 == b:
            runs[-1][0] = b
            runs[-1][1] += 1
        else:
            runs.append([b, 1])
    return tuple((lo, n) for lo, n in runs)


def _excludes(a: Form, b: Form) -> bool:
    """True if a `nonzero` register field of `a` is fixed to zero by `b`."""
    return any(
        isinstance(f.kind, Reg)
        and f.kind.nonzero
        and f.mask & b.mask == f.mask
        and not f.mask & b.fixed
        for f in a.fields.values()
    )


def overlap(a: Form, b: Form) -> bool:
    """True if some word decodes as both forms."""
    if a.width != b.width or (a.fixed ^ b.fixed) & a.mask & b.mask:
        return False
    return not (_excludes(a, b) or _excludes(b, a))


class FormTable:
    """The instruction set: forms indexed by opcode and by mnemonic.

    Construction checks the table itself: mnemonics are unique, each form's
    width is what its first byte says, each fixes its six opcode bits, and no
    two forms overlap. A table that builds is unambiguous."""

    def __init__(self, forms: Iterable[Form], width_of: Callable[[int], int]):
        self.width_of = width_of
        self.forms = tuple(forms)
        self.by_mnemonic: dict[str, Form] = {}
        self.by_opcode: dict[int, list[Form]] = {}
        for f in self.forms:
            if f.mnemonic in self.by_mnemonic:
                raise ValueError(f"duplicate mnemonic {f.mnemonic}")
            top = 0b111111 << (f.width * 8 - 6)
            if f.mask & top != top:
                raise ValueError(f"{f.mnemonic}: opcode bits not fixed")
            if width_of(f.fixed >> (f.width * 8 - 8)) != f.width:
                raise ValueError(f"{f.mnemonic}: first byte implies another width")
            for g in self.by_opcode.get(f.opcode, []):
                if overlap(f, g):
                    raise ValueError(f"{f.mnemonic} and {g.mnemonic} match the same words")
            self.by_mnemonic[f.mnemonic] = f
            self.by_opcode.setdefault(f.opcode, []).append(f)

    def match(self, word: int, width: int, addr: int) -> tuple[Form, dict[str, int]] | None:
        """The one form `word` is, with its operand values; None if none."""
        for f in self.by_opcode.get(word >> (width * 8 - 6), ()):
            values = f.decode(word, addr)
            if values is not None:
                return f, values
        return None

    def form(self, mnemonic: str) -> Form:
        try:
            return self.by_mnemonic[mnemonic]
        except KeyError:
            raise AsmError(f"unsupported mnemonic: {mnemonic}") from None
