"""The far image's code on a machine in C (machine.c): aeon.emulate's, some thousand times as fast, for tests that draw whole frames.
What an instruction is comes from aeon.decoder and aeon.semantics; tests/test_machine.py runs both machines on the same code."""

import ctypes
import shutil
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from aeon import spr
from aeon.decoder import decode
from aeon.encoding import Flow
from aeon.harness import BYTEWISE, RETURN
from aeon.semantics import (
    BRANCH_IF,
    BRANCH_ON_FLAG,
    CACHE_MAINTENANCE,
    EVALUATE,
    MEMORY,
    SELECT,
    SET_FLAG,
)
from mt9700 import osd, riu

from hp_m27f import firmware, ram

SOURCE = Path(__file__).with_name("machine.c")
RAM_AT, IO_AT = 0xB0000000, 0xA0000000
STACK = 0xB000BE00  # where the firmware's main loop calls the stub from (test_stub.STACK_POINTER)
OPS = {n: k for k, n in enumerate(
    ["MOVI", "COPY", "ADDI", "ADD", "SUB", "ORI", "ANDI", "XORI", "OR", "AND", "XOR", "NAND", "SLLI", "SRLI", "SRAI", "SLL", "SRL", "SRA", "EXTBZ", "EXTBS", "EXTHZ", "EXTHS", "MUL", "MULI", "DIV", "DIVU", "FF1", "FL1", "STORE", "LOAD", "MFSPR", "MTSPR", "NOP", "SF", "SFI", "CMOV", "BR", "BRI", "BF", "BNF", "JUMP", "CALL", "JR", "CALLR"]
)}  # fmt: skip
RELATIONS = ("eq", "ne", "les", "gts", "leu", "gtu")
WHY = ("done", "no code", "too many instructions", "divided by 0", "unaligned", "a read of another width than its write", "a store to flash", "watched")  # fmt: skip


def available() -> bool:
    return shutil.which("cc") is not None


class Ins(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_uint32) for n in ("op", "d", "a", "b")),
        *((n, ctypes.c_int32) for n in ("i", "j")),
        *((n, ctypes.c_uint32) for n in ("len", "target")),
    ]  # fmt: skip


def _signed(x: int) -> int:
    return ((x & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000


def translated(ins) -> Ins | None:
    """One decoded instruction for the C; None if the tables give it no meaning."""
    m, v = ins.mnemonic, dict(ins.values)
    name = m.split(".")[-1]
    q = Ins(
        len=ins.length,
        d=v.get("D", 0),
        a=v.get("A", 0),
        b=v.get("B", 0),
        i=_signed(v.get("s", v.get("u", 0))),
        target=ins.targets[0] if ins.targets else 0,
    )
    if m in EVALUATE:
        special = {"movi": "MOVI", "movhi": "MOVI", "mov": "COPY", "mulu": "MUL"}
        q.op = OPS[special.get(name, name.upper())]
        if name == "movhi":
            q.i = _signed(v["u"] << 16)
        if m in ("bt.add", "bt.addi"):  # rD is its first operand too
            q.a, q.b = v["D"], v.get("A", 0)
    elif m in MEMORY:
        kind = MEMORY[m]
        q.op, q.i, q.j = (
            OPS["STORE" if kind.store else "LOAD"],
            v["o"],
            kind.width | 16 * kind.signed,
        )
    elif m in ("bg.mfspr", "bg.mtspr"):
        q.op = OPS[name.upper()]
    elif m in SET_FLAG or m in BRANCH_IF:
        c = SET_FLAG.get(m) or BRANCH_IF[m]
        q.op, q.j = (
            OPS[("SF" if m in SET_FLAG else "BR") + "I" * c.imm],
            RELATIONS.index(c.relation),
        )
    elif m in SELECT:
        first, second = SELECT[m]
        q.op, q.j = OPS["CMOV"], (first == "s") | 2 * (second in "si")
        q.target = v[second] & 0xFFFFFFFF if second in "si" else 0
    elif m in BRANCH_ON_FLAG:
        q.op = OPS["BF" if BRANCH_ON_FLAG[m] else "BNF"]
    elif ins.flow in (Flow.JUMP, Flow.CALL):
        q.op = OPS[ins.flow.name]
    elif ins.flow in (Flow.JUMP_REG, Flow.CALL_REG):
        q.op = OPS["JR" if ins.flow is Flow.JUMP_REG else "CALLR"]
    elif m in CACHE_MAINTENANCE or (ins.flow is Flow.NONE and m.endswith(".nop")):
        q.op = OPS["NOP"]
    else:
        return None
    return q


@cache
def library():
    d = tempfile.mkdtemp(prefix="machine")
    out = Path(d) / "machine.so"
    subprocess.run(["cc", "-std=c11", "-O2", "-shared", "-fPIC", str(SOURCE), "-o", str(out)], check=True, capture_output=True)  # fmt: skip
    lib = ctypes.CDLL(str(out))
    lib.machine_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.machine_run.restype = lib.machine_size.restype = ctypes.c_uint32
    return lib


FIELDS = np.dtype([
    ("flash", "u1", 1 << 20), ("flash_width", "u1", 1 << 20), ("bytewise", "u1", 1 << 20), ("at", "<i4", 1 << 20),
    ("ram", "u1", 0xC000), ("tag", "u1", 0xC000), ("io", "u1", 1 << 22), ("r", "<u4", 32), ("flag", "<u4"), ("sr", "<u4"),
    ("ms", "<u4"), ("low", "<u4"), ("ran", "<u8"), ("limit", "<u8"), ("stopped_at", "<u4"), ("touched", "<u4"), ("watch", "<u4"),
    ("log_n", "<u4"), ("log", "<u4", (1 << 20, 2)), ("data", "<u4"), ("high", "<u4"), ("select", "<u4"), ("ms_at", "<u4"),
    ("spr_sr", "<u4"), ("spr_count", "<u4"), ("spr_mode", "<u4"),
], align=True)  # fmt: skip


class Machine:
    """A linked program (aeon.openrisc.Linked) with RAM that holds noise but for its cleared statics, and constants in flash."""

    def __init__(self, program, seed: int, blobs: dict[int, bytes], copies=()):
        """copies: spans of RAM a program copies flash to by words and reads as the bytes and halves they hold, by its functions'
        names' beginnings: those are not held to the widths."""
        lib = library()
        assert lib.machine_size() == FIELDS.itemsize
        self.program, self.state = program, np.zeros((), FIELDS)
        s = self.state
        s["at"], s["sr"], s["limit"] = -1, spr.SR_INTERRUPTS | 1, 2_000_000_000
        bus = riu.bus_address
        s["data"], s["high"], s["select"] = (
            bus(osd.PORT_DATA),
            bus(osd.CODE_HIGH),
            bus(osd.PORT_SELECT),
        )
        s["ms_at"], s["spr_sr"], s["spr_count"], s["spr_mode"] = (
            firmware.MS_COUNTER,
            spr.SR,
            spr.TICK_COUNT,
            spr.TIMER_MODE,
        )
        for at, data in {program.base: program.image, **blobs}.items():
            s["flash"][at : at + len(data)] = np.frombuffer(data, np.uint8)
        for at, width in program.data_widths.items():
            if at >= program.rodata:
                s["flash_width"][at] = width
        tops = sorted(
            (at, n)
            for n, at in program.symbols.items()
            if at < program.rodata and ".L" not in n and "_slot" not in n
        )
        for (at, name), (end, _) in zip(tops, [*tops[1:], (program.rodata, "")], strict=True):
            s["bytewise"][at:end] = name in BYTEWISE or name.startswith(tuple(copies))
        s["ram"][ram.SCRATCH - RAM_AT :] = np.random.default_rng(seed).integers(
            0, 256, 0xC000 - (ram.SCRATCH - RAM_AT)
        )
        s["ram"][program["__bss_start"] - RAM_AT : program["__bss_end"] - RAM_AT] = (
            0  # as far_main clears them
        )
        self.instructions = self._code()

    def _code(self):
        p, found, todo = (
            self.program,
            [],
            [at for n, at in self.program.symbols.items() if at < self.program.rodata],
        )
        while todo:
            pc = todo.pop()
            while self.state["at"][pc] < 0:
                ins = decode(p.image, pc - p.base, base=p.base)
                q = translated(ins)
                if q is None:
                    break
                self.state["at"][pc] = len(found)
                found.append(q)
                todo += ins.targets
                if ins.flow in (Flow.JUMP, Flow.JUMP_REG):
                    break
                pc += ins.length
        return (Ins * len(found))(*found)

    def call(self, name: str, *args: int, watched=None) -> int:
        """watched: (address, what to do each time the code has stored there, before it goes on)."""
        s = self.state
        s["watch"] = watched[0] if watched else 0
        s["r"][1], s["r"][9], s["low"] = STACK, RETURN, 0xFFFFFFFF
        for k, x in enumerate(args):
            s["r"][3 + k] = x & 0xFFFFFFFF
        run = lambda pc: library().machine_run(
            s.ctypes.data, ctypes.addressof(self.instructions), pc, RETURN
        )
        why = run(self.program.symbols[name])
        while WHY[why] == "watched":
            watched[1]()
            why = run(int(s["stopped_at"]))
        assert not why, f"{WHY[why]} at pc {int(s['stopped_at']):#x} ({self.function(int(s['stopped_at']))}), address {int(s['touched']):#x}"  # fmt: skip
        return int(s["r"][11])

    def function(self, pc: int) -> str:
        return max(
            (at, n)
            for n, at in self.program.symbols.items()
            if at <= pc and ".L" not in n and "_slot" not in n
        )[1]

    @property
    def reach(self) -> int:
        """How far under its caller's the last call's stack came."""
        return STACK - int(self.state["low"])

    def read(self, at: int, n: int) -> bytes:
        return self.state["ram"][at - RAM_AT : at - RAM_AT + n].tobytes()

    def word(self, at: int) -> int:
        return int.from_bytes(self.read(at, 4), "little")

    def write(self, at: int, value: int, width: int = 4) -> None:
        k = at - RAM_AT
        self.state["ram"][k : k + width] = np.frombuffer(
            (int(value) & 0xFFFFFFFF).to_bytes(4, "little")[:width], np.uint8
        )
        self.state["tag"][k : k + width] = [width | i << 4 for i in range(width)]

    def port(self) -> np.ndarray:
        """The stores to the OSD's port since last asked: (register's bus address, value)."""
        n = int(self.state["log_n"])
        assert n < 1 << 20
        self.state["log_n"] = 0
        return self.state["log"][:n].copy()
