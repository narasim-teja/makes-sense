"""Known values (constant propagation over the control-flow graph).

`propagate` yields each instruction of a decoded listing with the register
values known just before it runs. A value is known when the code computed it
on every path that reaches the instruction. Values are numbers (`Const`) or
stack-frame addresses (`Frame`); see `aeon.semantics`.

The graph: blocks start at pc-relative branch targets and after control flow.
Edges are fall-through, branch and jump targets, and the return from a call.
Where paths join, a value stays known only if every incoming path agrees.
The compare flag is tracked too. A branch whose condition the known values
decide follows only the edge that can run (conditional constant
propagation), and `cmov` takes the side the flag picks. Instructions on
paths that cannot run are not yielded.

- Function entries (call targets) start with r1 = Frame(0) and nothing else.
  Blocks with no known predecessor start with nothing known.
- A call keeps only the callee-saved registers (`aeon.abi`).
- Word stores to the current frame are remembered and word loads from it
  read them back, so register spills are followed. A store through an
  unknown pointer is assumed not to hit the frame; a byte or halfword store
  to the frame forgets the slot.

Jump tables: `jumps` maps an indirect jump's address to the targets of its
table (`aeon.program` finds and reads them), and those become edges.
Blind spots: other indirect jumps are not followed, so a block they reach
starts with nothing known. Frame slots assume no other code writes the frame
by pointer. An `unknown` word forgets everything. r0 is always 0.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from .abi import CALLEE_SAVED, STACK_POINTER
from .decoder import Instruction
from .encoding import Flow
from .semantics import (
    BRANCH_IF,
    BRANCH_ON_FLAG,
    EVALUATE,
    MASK,
    MEMORY,
    SELECT,
    SET_FLAG,
    Const,
    Frame,
    Value,
    decide,
    select,
    writes_flag,
)

CALLS = frozenset({Flow.CALL, Flow.CALL_REG})  # execution resumes at the next instruction
FALLS_THROUGH = frozenset({Flow.NONE, Flow.BRANCH}) | CALLS
ZERO = Const(0, False)
WORD = 4

Regs = Mapping[int, Value]

__all__ = [
    "MASK",
    "Const",
    "Frame",
    "Regs",
    "Value",
    "constant",
    "falls_through",
    "propagate",
    "reachable",
]


def falls_through(ins: Instruction) -> bool:
    """Whether execution can go on to the next instruction (an unknown word might)."""
    return not ins.known or ins.flow in FALLS_THROUGH


def constant(regs: Regs, r: int) -> int | None:
    """Register r's number, if known (r0 is 0)."""
    if r == 0:
        return 0
    v = regs.get(r)
    return v.value if isinstance(v, Const) else None


@dataclass
class _State:
    regs: dict[int, Value] = field(default_factory=dict)
    slots: dict[int, Value] = field(default_factory=dict)  # frame offset -> word
    flag: bool | None = None  # the compare flag, if known

    def get(self, r: int) -> Value | None:
        return ZERO if r == 0 else self.regs.get(r)


def _entry(seed: Mapping[int, Value]) -> _State:
    return _State({STACK_POINTER: Frame(0), **seed})


def _step(ins: Instruction, s: _State) -> None:
    """Apply one instruction to `s` in place."""
    if not ins.known:
        s.regs.clear()
        s.slots.clear()
        s.flag = None
        return
    v = ins.values
    result = None
    if ins.mnemonic in SELECT:
        result = select(ins.mnemonic, v, s.get, s.flag)
    kind = MEMORY.get(ins.mnemonic)
    if kind is not None:
        base = s.get(v["A"])
        if isinstance(base, Frame):
            off = base.offset + v["o"]
            if kind.store:
                for k in [k for k in s.slots if k < off + kind.width and off < k + WORD]:
                    del s.slots[k]
                data = s.get(v["B"])
                if kind.width == WORD and data is not None:
                    s.slots[off] = data
            elif kind.width == WORD:
                result = s.slots.get(off)
    elif (ev := EVALUATE.get(ins.mnemonic)) is not None:
        result = ev(v, s.get)
    if ins.mnemonic in SET_FLAG:
        s.flag = decide(SET_FLAG[ins.mnemonic], v, s.get)
    elif writes_flag(ins.mnemonic):
        s.flag = None
    for r in ins.written:
        s.regs.pop(r, None)
    if result is not None and v.get("D", 0) != 0:
        s.regs[v["D"]] = result
    if ins.flow in CALLS:
        s.regs = {r: x for r, x in s.regs.items() if r in CALLEE_SAVED}
        s.flag = None


def _meet(states: list[_State]) -> _State:
    """What every state agrees on."""
    if not states:
        return _State()
    first, *rest = states

    def common(get_map):
        return {
            k: x for k, x in get_map(first).items() if all(get_map(o).get(k) == x for o in rest)
        }

    flag = first.flag if all(o.flag == first.flag for o in rest) else None
    return _State(common(lambda s: s.regs), common(lambda s: s.slots), flag)


@dataclass
class _Block:
    lo: int  # listing index of the first instruction
    hi: int  # one past the last
    fall: int | None  # the block execution falls into, if it can
    taken: list[int]  # branch / jump targets
    preds: list[int]
    entry: bool  # a function entry: starts with r1 = Frame(0)

    @property
    def succs(self) -> list[int]:
        return ([self.fall] if self.fall is not None else []) + self.taken


def _feasible(b: _Block, last: Instruction, s: _State) -> list[int]:
    """The successors that can run, given the state at the block's end."""
    if last.known and last.flow is Flow.BRANCH:
        if last.mnemonic in BRANCH_IF:
            taken = decide(BRANCH_IF[last.mnemonic], last.values, s.get)
        else:
            want = BRANCH_ON_FLAG[last.mnemonic]
            taken = None if s.flag is None else s.flag == want
        if taken is True:
            return b.taken
        if taken is False:
            return [b.fall] if b.fall is not None else []
    return b.succs


def _blocks(listing: list[Instruction], jumps: Mapping[int, Sequence[int]]) -> list[_Block]:
    index = {ins.addr: k for k, ins in enumerate(listing)}
    targets = {index[t] for ins in listing for t in ins.targets if t in index}
    targets |= {index[t] for ts in jumps.values() for t in ts if t in index}
    entries = {index[t] for ins in listing if ins.flow in CALLS for t in ins.targets if t in index}
    ends = {k + 1 for k, ins in enumerate(listing) if not ins.known or ins.flow is not Flow.NONE}
    bounds = sorted({0, len(listing)} | targets | ends)  # block starts, then the end
    blocks = [_Block(lo, hi, None, [], [], lo in entries) for lo, hi in pairwise(bounds)]
    at = {b.lo: n for n, b in enumerate(blocks)}
    for b in blocks:
        last = listing[b.hi - 1]
        if b.hi in at and falls_through(last):
            b.fall = at[b.hi]
        if last.known and last.flow in (Flow.BRANCH, Flow.JUMP):
            b.taken = [at[index[t]] for t in last.targets if t in index]
        if last.addr in jumps:
            b.taken = [at[index[t]] for t in jumps[last.addr] if t in index]
    for n, b in enumerate(blocks):
        for s in b.succs:
            blocks[s].preds.append(n)
    return blocks


def reachable(
    listing: Iterable[Instruction], jumps: Mapping[int, Sequence[int]] | None = None
) -> frozenset[int]:
    """Addresses of the instructions the listing's first one can reach, along
    every edge (both ways at each branch; calls return)."""
    listing = list(listing)
    blocks = _blocks(listing, jumps or {})
    seen, work = set(), [0] if blocks else []
    while work:
        if (n := work.pop()) not in seen:
            seen.add(n)
            work.extend(blocks[n].succs)
    return frozenset(i.addr for n in seen for i in listing[blocks[n].lo : blocks[n].hi])


def propagate(
    listing: Iterable[Instruction],
    entry: Mapping[int, Value] | None = None,
    jumps: Mapping[int, Sequence[int]] | None = None,
) -> Iterator[tuple[Instruction, Regs]]:
    """Yield (instruction, register values known before it) in listing order.

    `entry`, if given, makes the listing's first instruction a function
    entry with these extra register values (for analysing one function as
    called with known arguments). `jumps` adds jump-table edges."""
    listing = list(listing)
    blocks = _blocks(listing, jumps or {})
    if entry is not None and blocks:
        blocks[0].entry = True
    seed = dict(entry or {})
    out: list[_State | None] = [None] * len(blocks)  # None: not reached yet
    feasible: list[frozenset[int]] = [frozenset()] * len(blocks)

    def start(n: int) -> _State | None:
        """The state entering block n, or None if no path reaches it."""
        b = blocks[n]
        if b.entry:
            return _entry(seed if n == 0 else {})
        if not b.preds:
            return _State()
        reached = [out[p] for p in b.preds if out[p] is not None and n in feasible[p]]
        return _meet(reached) if reached else None

    work = [n for n, b in enumerate(blocks) if b.entry or not b.preds]
    while work:
        n = work.pop()
        s = start(n)
        if s is None:
            continue
        for ins in listing[blocks[n].lo : blocks[n].hi]:
            _step(ins, s)
        edges = frozenset(_feasible(blocks[n], listing[blocks[n].hi - 1], s))
        if s != out[n] or edges != feasible[n]:
            out[n], feasible[n] = s, edges
            work.extend(edges)

    for n, b in enumerate(blocks):
        s = start(n)
        if s is None:
            continue  # no path reaches it
        for ins in listing[b.lo : b.hi]:
            yield ins, dict(s.regs)
            _step(ins, s)
