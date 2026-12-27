"""Worst-case stack depth, over the call graph.

A function's own depth is the lowest stack byte it touches, below its entry
stack pointer r1: where r1 points (`aeon.values` tracks it as a frame
offset), or a load or store relative to the frame (code may keep words below
r1 without moving it). Its worst depth is the larger of that and, for each
call it makes, r1's depth at the call plus the callee's worst depth. An
indirect call (`jalr`) may reach any function in `Program.indirect_entries`,
so it counts the worst of those: an upper bound, as tight as that set.

What cannot be bounded is reported, not dropped: places where r1's offset
is unknown, and recursion (a function reached again from itself). A depth
with either counts each recursion once and is a lower bound. `cycles` gives
each recursion through direct calls with the most one more trip round it can
add, so the depth for n trips is the bound plus n times that.
"""

from dataclasses import dataclass, field
from functools import cached_property

from .encoding import Flow
from .memory import access
from .program import Program
from .semantics import Frame

INDIRECT = -1  # callee of an indirect call


@dataclass(frozen=True)
class Call:
    at: int
    depth: int | None  # r1's depth below the caller's entry at the call
    callee: int  # entry, or INDIRECT


@dataclass(frozen=True)
class FunctionFrame:
    own: int  # deepest stack byte the function itself touches
    calls: tuple[Call, ...]
    unknown: tuple[int, ...]  # instructions where r1's offset is unknown


@dataclass(frozen=True)
class Depth:
    bytes: int
    chain: tuple[int, ...]  # entries along the deepest path
    unknown: frozenset[int] = field(default_factory=frozenset)  # where r1 was unknown
    recursive: frozenset[int] = field(default_factory=frozenset)  # entries reached from themselves

    @property
    def exact(self) -> bool:
        return not (self.unknown or self.recursive)


@dataclass(frozen=True)
class Cycle:
    functions: frozenset[int]  # mutually recursive through direct calls
    trip: int  # at most this many bytes more per extra trip round the cycle


class StackAnalysis:
    def __init__(self, program: Program):
        self.program = program
        self._frames: dict[int, FunctionFrame] = {}
        self._depths: dict[int, Depth] = {}
        self._open: set[int] = set()

    def frame(self, entry: int) -> FunctionFrame:
        if entry not in self._frames:
            own, calls, unknown = 0, [], []
            for ins, regs in self.program.specialize(entry, {}):
                sp = regs.get(1)
                depth = -sp.offset if isinstance(sp, Frame) else None
                if depth is None:
                    unknown.append(ins.addr)
                else:
                    own = max(own, depth)
                if (a := access(ins, regs)) is not None and a.frame_offset is not None:
                    own = max(own, -a.frame_offset)
                if (callee := self.program.entered(ins)) is not None:
                    calls.append(Call(ins.addr, depth, callee))
                elif ins.flow is Flow.CALL_REG:
                    calls.append(Call(ins.addr, depth, INDIRECT))
            self._frames[entry] = FunctionFrame(own, tuple(calls), tuple(unknown))
        return self._frames[entry]

    @cached_property
    def _indirect(self) -> Depth:
        """The worst depth an indirect call can reach."""
        targets = sorted(self.program.indirect_entries)
        return max((self.depth(t) for t in targets), key=lambda d: d.bytes, default=Depth(0, ()))

    def depth(self, entry: int) -> Depth:
        if entry in self._depths:
            return self._depths[entry]
        if entry in self._open:  # recursion: the cycle adds nothing countable
            return Depth(0, (entry,), recursive=frozenset({entry}))
        self._open.add(entry)
        f = self.frame(entry)
        best, chain = f.own, (entry,)
        unknown, recursive = set(f.unknown), set()
        for c in f.calls:
            sub = self._indirect if c.callee == INDIRECT else self.depth(c.callee)
            unknown |= sub.unknown
            recursive |= sub.recursive
            if c.depth is not None and c.depth + sub.bytes > best:
                best, chain = c.depth + sub.bytes, (entry, *sub.chain)
        self._open.discard(entry)
        result = Depth(best, chain, frozenset(unknown), frozenset(recursive))
        self._depths[entry] = result
        return result

    @cached_property
    def cycles(self) -> list[Cycle]:
        """The direct-call recursions: strongly connected parts of the call
        graph without indirect calls. A trip round one passes each function
        at most once, at one of its calls into the cycle, so the sum over the
        functions of their deepest such call bounds it."""
        graph = {
            f: {c.callee for c in self.frame(f).calls if c.callee != INDIRECT}
            for f in self.program.functions
        }
        out = []
        for part in _strongly_connected(graph):
            if len(part) > 1 or next(iter(part)) in graph[next(iter(part))]:
                trip = sum(
                    max((c.depth or 0) for c in self.frame(f).calls if c.callee in part)
                    for f in part
                )
                out.append(Cycle(frozenset(part), trip))
        return out


def _strongly_connected(graph: dict[int, set[int]]) -> list[set[int]]:
    """Tarjan's algorithm, iterative (call chains run deeper than Python's stack)."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on: set[int] = set()
    parts: list[set[int]] = []
    for root, children in graph.items():
        if root in index:
            continue
        work = [(root, iter(children))]
        index[root] = low[root] = len(index)
        stack.append(root)
        on.add(root)
        while work:
            v, children = work[-1]
            w = next((w for w in children if w in graph), None)
            if w is not None:
                if w not in index:
                    index[w] = low[w] = len(index)
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(graph[w])))
                elif w in on:
                    low[v] = min(low[v], index[w])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                part = set()
                while True:
                    w = stack.pop()
                    on.discard(w)
                    part.add(w)
                    if w == v:
                        break
                parts.append(part)
    return parts
