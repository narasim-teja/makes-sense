"""Decoded code as a program: functions, callers, call arguments, jump tables.

The code is one or more regions (an image's exception vectors and its main
code, say). A function's extent runs from its entry to the next entry.

Entries are the targets of pc-relative calls (`bg.jal`/`bn.jal`), the
entries given (exception vectors, handlers), and code found by structure:
inside an extent, the first instruction its entry cannot reach that follows
one which does not fall through starts another function. Such code is reached
only from outside: through a pointer, by a tail call, or not at all. A
pc-relative jump to an entry is a tail call (the compiler's `return f(...)`)
and counts as a call. `indirect_entries` are the functions whose address the
image holds as a data word or the code builds as a constant: those an
indirect call (`jalr`) may reach. The entries given are not among them: they
are reached by the hardware, and their addresses (0x200, 0x500) are also
common numbers. `call_sites` reports the constant arguments
(r3..r8, `aeon.abi`) known at each call, from `aeon.values`.

Jump tables are found by the compiled shape of a `switch`: `bt.add rY, rZ`
(table base plus scaled index, exactly one of them a known constant), then
`lwz rX, o(rY)`, then `jr rX`. The table at base + o is read from the image in
its data byte order, entry by entry, while each entry is an instruction start
in the same function. Every analysis then follows those edges. Finding a
table can reveal another (a switch inside a case), so the search repeats; it
only ever adds tables, so it ends.

Entries and tables depend on each other (a table stops at its function's
end; a case reached only through a table is not another function), so they
are found together: split with the tables known, read the tables again in
the new extents, until neither changes. Entries are only ever added, so this
ends too.
"""

import bisect
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

from .abi import ARGUMENTS
from .decoder import Instruction, decode_region
from .encoding import Flow
from .semantics import MASK, Const
from .values import Regs, Value, constant, falls_through, propagate, reachable

Tables = dict[int, list[int]]  # indirect jump address -> its table's targets


@dataclass(frozen=True)
class CallSite:
    ins: Instruction
    caller: int | None  # entry of the function containing the call
    args: Mapping[int, int]  # register -> known constant value
    tail: bool  # a jump to the entry, not a jal

    def arg(self, n: int) -> int | None:
        """The n-th argument (0 = r3), if known."""
        return self.args.get(ARGUMENTS[n])


class Program:
    def __init__(
        self,
        image: bytes,
        regions: Sequence[tuple[int, int]],
        *,
        data_order: str,
        base: int = 0,
        entries: frozenset[int] = frozenset(),
    ):
        """Decode each `image[start:end]` in `regions` (offsets). `base` is
        the address of `image[0]`; `data_order` ("little" or "big") is how
        the build stores data words, needed to read jump tables and pointers.
        `entries`: function entries no call reaches (exception vectors and
        the handlers they jump to)."""
        if data_order not in ("little", "big"):
            raise ValueError(f"data_order must be 'little' or 'big', not {data_order!r}")
        self.image, self.base, self.data_order = image, base, data_order
        self.entries = entries
        self.instructions = [
            ins
            for start, end in sorted(regions)
            for ins in decode_region(image, start, base=base, nbytes=end - start)
        ]
        self._addrs = [i.addr for i in self.instructions]
        self._at = {i.addr: i for i in self.instructions}

    def at(self, addr: int) -> Instruction:
        return self._at[addr]

    def listing(self, start: int, count: int) -> list[Instruction]:
        k = bisect.bisect_left(self._addrs, start)
        return self.instructions[k : k + count]

    @cached_property
    def called(self) -> frozenset[int]:
        """Targets of pc-relative calls."""
        return frozenset(ins.targets[0] for ins in self.instructions if ins.flow is Flow.CALL)

    @cached_property
    def _layout(self) -> tuple[list[int], Tables]:
        """(function entries, jump tables), found together (see the module)."""
        functions = sorted(self.called | self.entries)
        while True:
            tables = self._find_tables(functions)
            split = self._split(functions, tables)
            if split == functions:
                return functions, tables
            functions = split

    @property
    def functions(self) -> list[int]:
        return self._layout[0]

    @property
    def jump_tables(self) -> Tables:
        """Indirect jump address -> the targets its table holds."""
        return self._layout[1]

    @cached_property
    def _entries(self) -> frozenset[int]:
        return frozenset(self.functions)

    @cached_property
    def indirect_entries(self) -> frozenset[int]:
        """Functions an indirect call may reach: those whose address is an
        aligned data word of the image or a constant the code builds, except
        the entries given (see the module)."""
        words = {self._word(a) for a in range(self.base + -self.base % 4, self._end - 3, 4)}
        built = {
            v.value
            for _, regs in propagate(self.instructions, jumps=self.jump_tables)
            for v in regs.values()
            if isinstance(v, Const)
        }
        return (self._entries - self.entries) & (words | built)

    def entered(self, ins: Instruction) -> int | None:
        """The function `ins` transfers to (a call or a tail call), if any."""
        if ins.flow is Flow.CALL or (ins.flow is Flow.JUMP and ins.targets[0] in self._entries):
            return ins.targets[0]
        return None

    @cached_property
    def callers(self) -> dict[int, list[int]]:
        """Function entry -> addresses of the calls and tail calls to it."""
        out: dict[int, list[int]] = {}
        for ins in self.instructions:
            if (f := self.entered(ins)) is not None:
                out.setdefault(f, []).append(ins.addr)
        return out

    def function_of(self, addr: int) -> int | None:
        k = bisect.bisect_right(self.functions, addr) - 1
        return self.functions[k] if k >= 0 else None

    def body(self, entry: int) -> list[Instruction]:
        """Instructions from `entry` to the next function entry."""
        return self._span(*self._extent(entry, self.functions))

    def _span(self, lo: int, hi: int) -> list[Instruction]:
        return self.instructions[
            bisect.bisect_left(self._addrs, lo) : bisect.bisect_left(self._addrs, hi)
        ]

    @property
    def _end(self) -> int:
        return self.base + len(self.image)

    def _word(self, addr: int) -> int | None:
        off = addr - self.base
        if not 0 <= off <= len(self.image) - 4:
            return None
        return int.from_bytes(self.image[off : off + 4], self.data_order)

    def _extent(self, addr: int, functions: Sequence[int]) -> tuple[int, int]:
        """[entry, next entry) of the function containing `addr`."""
        k = bisect.bisect_right(functions, addr)
        lo = functions[k - 1] if k else self._addrs[0]
        hi = functions[k] if k < len(functions) else self._addrs[-1] + 1
        return lo, hi

    def _split(self, functions: list[int], tables: Tables) -> list[int]:
        """`functions` plus the entries found inside their extents: the first
        unreachable instruction after one that does not fall through. What
        follows it is the new function's, so each new entry is examined in
        turn, until none appears."""
        found, todo = set(functions), functions
        while todo:
            ordered, new = sorted(found), []
            for f in todo:
                body = self._span(*self._extent(f, ordered))
                seen = reachable(body, tables)
                for prev, ins in pairwise(body):
                    if ins.addr not in seen and not falls_through(prev):
                        new.append(ins.addr)
                        break
            found.update(new)
            todo = new
        return sorted(found)

    @staticmethod
    def _switch_base(window: list[tuple[Instruction, Regs]]) -> int | None:
        """The table address, if `window` (add, load, jr) is a compiled switch."""
        (add, at_add), (load, _), (jr, _) = window
        if not (load.mnemonic in ("bn.lwz", "bg.lwz") and add.mnemonic == "bt.add"):
            return None
        if load.values["D"] != jr.values["A"] or add.values["D"] != load.values["A"]:
            return None
        known = [
            c for r in (add.values["D"], add.values["A"]) if (c := constant(at_add, r)) is not None
        ]
        return (known[0] + load.values["o"]) & MASK if len(known) == 1 else None

    def _tables(self, jumps: Tables, functions: Sequence[int]) -> Tables:
        """`jumps` plus the tables found when its edges are followed."""
        out = dict(jumps)
        window: list[tuple[Instruction, Regs]] = []
        for ins, regs in propagate(self.instructions, jumps=jumps):
            window = [*window[-2:], (ins, regs)]
            if ins.flow is not Flow.JUMP_REG or ins.addr in out or len(window) < 3:
                continue
            if (base := self._switch_base(window)) is None:
                continue
            lo, hi = self._extent(ins.addr, functions)
            targets, addr = [], base
            while (w := self._word(addr)) is not None and w in self._at and lo <= w < hi:
                targets.append(w)
                addr += 4
            if targets:
                out[ins.addr] = targets
        return out

    def _find_tables(self, functions: Sequence[int]) -> Tables:
        jumps: Tables = {}
        while (found := self._tables(jumps, functions)) != jumps:
            jumps = found
        return jumps

    def _sites(self, stream) -> Iterator[tuple[int, CallSite]]:
        for ins, regs in stream:
            if (f := self.entered(ins)) is not None:
                args = {r: c for r in ARGUMENTS if (c := constant(regs, r)) is not None}
                yield f, CallSite(ins, self.function_of(ins.addr), args, ins.flow is Flow.JUMP)

    @cached_property
    def call_sites(self) -> dict[int, list[CallSite]]:
        """Callee entry -> its call sites with known constant arguments."""
        out: dict[int, list[CallSite]] = {}
        for f, site in self._sites(propagate(self.instructions, jumps=self.jump_tables)):
            out.setdefault(f, []).append(site)
        return out

    def specialize(self, entry: int, args: Mapping[int, int]):
        """(instruction, values) through the function at `entry`, as if called
        with the given constant register arguments."""
        seed: dict[int, Value] = {r: Const(v, False) for r, v in args.items()}
        return list(propagate(self.body(entry), entry=seed, jumps=self.jump_tables))

    def calls_from(self, entry: int, args: Mapping[int, int]) -> list[CallSite]:
        """The calls the function at `entry` makes when called with `args`."""
        return [site for _, site in self._sites(self.specialize(entry, args))]

    def contexts(self, entry: int, depth: int = 2) -> list[CallSite]:
        """The calls to `entry`, with arguments resolved through callers.

        A call site whose arguments are not all known is re-analysed inside
        its calling function, once per context that function is itself
        called in (recursively, up to `depth` levels). A context in which
        the call cannot run drops out. The plain call site is kept when its
        caller has no known callers or is also reached through a pointer
        (`indirect_entries`). Distinct argument sets are kept, so a site can
        appear several times, once per set."""
        return list(self._contexts(entry, depth))

    def _contexts(self, entry: int, depth: int) -> Iterator[CallSite]:
        seen: set[tuple[int, tuple]] = set()
        for site in self.call_sites.get(entry, []):
            resolved = [site]
            if depth > 0 and site.caller is not None and len(site.args) < len(ARGUMENTS):
                outer = (
                    self._contexts(site.caller, depth - 1)
                    if self.call_sites.get(site.caller)
                    else []
                )
                outer = list(outer)
                if outer:
                    resolved = [
                        s
                        for ctx in {tuple(sorted(o.args.items())) for o in outer}
                        for s in self.calls_from(site.caller, dict(ctx))
                        if s.ins.addr == site.ins.addr
                    ]
                    if site.caller in self.indirect_entries:  # its pointer callers are unseen
                        resolved.append(site)
            for s in resolved:
                key = (s.ins.addr, tuple(sorted(s.args.items())))
                if key not in seen:
                    seen.add(key)
                    yield s

    def calls_in(self, entry: int) -> Iterator[CallSite]:
        """Call sites inside the function at `entry`, in address order."""
        sites = [s for ss in self.call_sites.values() for s in ss if s.caller == entry]
        return iter(sorted(sites, key=lambda s: s.ins.addr))
