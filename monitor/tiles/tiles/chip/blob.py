"""The model as a chip holds it in flash: one blob, the same bytes on every display and on the page.

A header (magic, length, CRC-32, the number of lands), the tables, each layer's weights with the shifts of its 16-bit inputs and
its requantisation, then the biomes: each one's climate and traits, in the form RAM holds them (tiles.chip.state). `layout()` gives
the offsets, and chip.h has them.

- Rows of weights are padded with zeros to a multiple of 4 inputs, so the C's sums run 4 at a time over whatever lies there.
- What every part shares (the weather's context, then ecointeger.common) is written once a step, in 16 bits: the shifts of its
  features are the same in each layer that reads it (`_shared_shifts` checks). A layer that reads it keeps those weights apart, so
  their sums are made once a step, not once a column or slot.
"""

import zlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch

from .. import ecointeger, ecolearn, ecomodel, integer
from .. import ecosystem as eco
from .state import lands, within

# the model the page serves and a build for a monitor takes, unless told otherwise
MODEL = Path(__file__).resolve().parents[3] / "web/public/model.bin"
MAGIC = int.from_bytes(b"ECO1", "little")
HEADER = 16  # magic, length, CRC-32 of what follows, the number of lands

# ---------------------------------------------------------------- the layers

# the network's layers, in ecointeger.quantize's names
LAYERS = (
    "glob0", "glob1", "glob2", "body0", "body1", "body2", "col1", "col2", "col_out0", "kind0", "kind1",
    "do0", "do1", "fate0", "fate1", "fate2", "come0", "come1",
)  # fmt: skip
TAPS = {"col1": 3, "col2": 3}  # convolutions along the land
SHARING = ("col1", "body0")  # what reads the shared part, after its own inputs (each tap's)
_HILLS = ecomodel.State.of(eco.new([0], [eco.HILLS]), np.zeros(1, int))  # any state, for the sizes
SHARED = ecomodel.CONTEXT + len(ecointeger.common(ecointeger.Ints.of(_HILLS)).top)
# The step copies a layer's weights to RAM a chunk of rows at a time, each weight once a step: the bytes there is room for, and the
# rows whose requantisations there is.
WBUF, CHUNK_ROWS = 4096, 64


def four(n: int) -> int:
    """n inputs with their padding: the C sums them 4 at a time."""
    return -(-n // 4) * 4


@dataclass(frozen=True)
class Shape:
    """A layer as the chip holds it: its outputs (32-bit if it `ends` a network, else 8-bit) and its own inputs, a tap's
    (16-bit features if `first`, else 8-bit)."""

    outputs: int
    own: int
    taps: int
    shares: bool
    wide: bool  # int16 weights
    first: bool
    ends: bool

    @property
    def weight(self) -> np.dtype:
        return np.dtype("<i2") if self.wide else np.dtype(np.int8)

    @property
    def inputs(self) -> int:
        """A row's own inputs, padded: the taps side by side, as the columns lie in RAM."""
        return four(self.taps * self.own)

    @property
    def step(self) -> int:
        """Bytes from one row's inputs to the next's: a tap's own inputs, or a whole padded row."""
        return (self.own if self.taps > 1 else self.inputs) * (2 if self.first else 1)

    @property
    def stride(self) -> int:
        return self.inputs * self.weight.itemsize

    @property
    def shared_stride(self) -> int:
        return self.taps * four(SHARED) * self.weight.itemsize if self.shares else 0


@cache
def untrained(seed: int = 0) -> ecointeger.Params:
    """A model never trained, in integers: the shapes, which are all that the layout depends on."""
    w = eco.new(range(4), list(eco.BIOMES.values()))
    probe = ecomodel.State.of(w, np.arange(4))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        m = ecomodel.Student(probe).eval()
    m.rounded("watching", True)
    m.step(probe, ecolearn.draws(np.random.default_rng(seed), 4, "cpu"))
    m.rounded("watching", False)
    return ecointeger.quantize(m, probe)


def trained(run: Path) -> ecointeger.Params:
    """A trained run (tiles.ecolearn) in integers."""
    return ecointeger.quantize(ecolearn.load(run), _HILLS)


@cache
def shapes() -> dict[str, Shape]:
    p = untrained()
    assert set(p.layers) == set(LAYERS)
    out = {}
    for name in LAYERS:
        layer = p.layers[name]
        taps, shares, (o, i) = TAPS.get(name, 1), name in SHARING, layer.w.shape
        out[name] = Shape(
            o, i // taps - SHARED * shares, taps, shares, layer.w.dtype == np.int16, layer.in_shift is not None,
            (layer.rq.lo, layer.rq.hi) == integer.WIDE,
        )  # fmt: skip
        assert out[name].ends or (layer.rq.lo, layer.rq.hi) == integer.HIDDEN_U8, name
    return out


# ---------------------------------------------------------------- the blob

# a requantisation in two words: b, then m, pre, sat and shift in the bits below
RQ_SHIFTS = {"m": 0, "pre": 15, "sat": 21, "shift": 26}
RQ_BITS = {"m": 15, "pre": 6, "sat": 5, "shift": 5}


def _requant(rq: integer.Requant) -> np.ndarray:
    word = np.zeros(len(rq.m), np.int64)
    for name, shift in RQ_SHIFTS.items():
        word |= within(getattr(rq, name), 0, 2 ** RQ_BITS[name] - 1, name) << shift
    return (np.stack([rq.b, word], 1) & 0xFFFFFFFF).astype("<u4")


def _padded(w: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([w, np.zeros((*w.shape[:-1], n - w.shape[-1]), w.dtype)], -1)


def _shared_shifts(p: ecointeger.Params) -> np.ndarray:
    """The shifts of the context, ecointeger.common and ecointeger.pooled: the weather reads the last two, the layers of
    SHARING the first two, and one 16-bit copy of them serves all three."""
    weather = p.layers["glob0"].in_shift
    first = p.layers["body0"].in_shift[shapes()["body0"].own :]
    out = np.concatenate([first[: ecomodel.CONTEXT], weather])
    for name in SHARING:
        sh = shapes()[name]
        per_tap = p.layers[name].in_shift.reshape(sh.taps, -1)
        assert (per_tap[:, sh.own :] == out[:SHARED]).all(), "the shared part has two scales"
        assert (per_tap == per_tap[0]).all(), "the taps have two scales"
    return out


def _quarter() -> np.ndarray:
    """ecointeger.SINE's first quarter wave and its top, which give the rest."""
    q = len(ecointeger.SINE) // 4
    rise = ecointeger.SINE[: q + 1]
    half = np.concatenate([rise[:-1], rise[:0:-1]])
    assert (np.concatenate([half, -half]) == ecointeger.SINE).all()
    return rise


def parts(p: ecointeger.Params, biomes: list[eco.Biome]) -> list[tuple[str, np.ndarray]]:
    """Every array of the blob, in order: the lands last, so that their number moves no other."""
    out = [
        ("softplus", integer.SOFTPLUS.astype("<u2")),
        ("log", integer.LOG_MANTISSA.astype("<u2")),
        ("quarter", _quarter().astype("<i2")),
        ("shared_in", _shared_shifts(p).astype(np.int8)),
    ]
    for name, sh in shapes().items():
        layer = p.layers[name]
        w = layer.w.astype(sh.weight).reshape(sh.outputs, sh.taps, -1)
        assert w.shape[2] == sh.own + SHARED * sh.shares, name
        own = w[:, :, : sh.own].reshape(sh.outputs, -1)
        out.append((f"{name}_w", _padded(own, sh.inputs)))
        if sh.shares:
            out.append((f"{name}_ws", _padded(w[:, :, sh.own :], four(SHARED))))
        if sh.first and name != "glob0":
            out.append((f"{name}_in", layer.in_shift[: sh.own].astype(np.int8)))
        out.append((f"{name}_rq", _requant(layer.rq)))
    out.append(("lands", lands(biomes)))
    return out


def layout() -> dict[str, int]:
    """Each array's offset from the blob's start, word-aligned."""
    off, at = {}, HEADER
    for name, a in parts(untrained(), list(eco.BIOMES.values())):
        off[name] = at
        at += four(a.nbytes)
    return off


def blob(p: ecointeger.Params, biomes: list[eco.Biome] | None = None) -> bytes:
    """The blob of a model and its biomes (tiles.ecosystem.BIOMES, if none are given)."""
    biomes = list(eco.BIOMES.values()) if biomes is None else biomes
    body = b"".join(
        raw + bytes(-len(raw) % 4) for raw in (a.tobytes() for _, a in parts(p, biomes))
    )
    head = [MAGIC, HEADER + len(body), zlib.crc32(body), len(biomes)]
    return b"".join(int(v).to_bytes(4, "little") for v in head) + body


class BlobError(ValueError):
    """These bytes are not a blob the program can run."""


def parameters(raw: bytes) -> ecointeger.Params:
    """The integer layers of a blob: what `blob` was made from, all the rule needs to step. Refuses bytes that are not the whole
    of a blob, or not one of this program's layout, tables and biomes."""
    magic, length, crc, _ = (int.from_bytes(raw[k : k + 4], "little") for k in range(0, HEADER, 4))
    if magic != MAGIC:
        raise BlobError("it does not begin with a blob's magic word")
    if length != len(raw):
        raise BlobError(f"it is {len(raw)} bytes long; its header says {length}")
    if crc != zlib.crc32(raw[HEADER:]):
        raise BlobError("its CRC-32 is not the one in its header")
    if length != len(blob(untrained())):
        raise BlobError("it is not laid out as this program reads one")
    p = _parameters(raw)
    if blob(p) != raw:
        raise BlobError("its tables or its biomes are not this program's")
    return p


def _parameters(raw: bytes) -> ecointeger.Params:
    at = layout()
    array = lambda name, dtype, *shape: np.frombuffer(raw, dtype, int(np.prod(shape)), at[name]).reshape(shape)  # fmt: skip
    shared = array("shared_in", np.int8, ecomodel.CONTEXT + shapes()["glob0"].own).astype(np.int64)
    layers = {}
    for name, sh in shapes().items():
        w = array(f"{name}_w", sh.weight, sh.outputs, sh.inputs)[:, : sh.taps * sh.own]
        w = w.reshape(sh.outputs, sh.taps, sh.own)
        if sh.shares:
            ws = array(f"{name}_ws", sh.weight, sh.outputs, sh.taps, four(SHARED))
            w = np.concatenate([w, ws[:, :, :SHARED]], -1)
        reads = None
        if name == "glob0":
            reads = shared[ecomodel.CONTEXT :]
        elif sh.first:
            own = array(f"{name}_in", np.int8, sh.own).astype(np.int64)
            reads = np.tile(np.concatenate([own, shared[: SHARED * sh.shares]]), sh.taps)
        b, word = array(f"{name}_rq", "<u4", sh.outputs, 2).astype(np.int64).T
        field = {k: word >> shift & 2 ** RQ_BITS[k] - 1 for k, shift in RQ_SHIFTS.items()}
        lo, hi = integer.WIDE if sh.ends else integer.HIDDEN_U8
        rq = integer.Requant(**field, b=(b ^ 2**31) - 2**31, lo=lo, hi=hi)
        layers[name] = integer.Layer(w.reshape(sh.outputs, -1).copy(), rq, reads)
    return ecointeger.Params(layers, {})


def model(path: Path = MODEL) -> ecointeger.Params:
    """A model in integers: from its blob, or from a trained run's folder."""
    return trained(path) if path.is_dir() else parameters(path.read_bytes())


# ---------------------------------------------------------------- what the C reads


def chunk(sh: Shape, stride: int) -> int:
    """Rows of a layer's weights in RAM at once."""
    return min(CHUNK_ROWS, WBUF // stride, sh.outputs)


def defines() -> dict[str, int]:
    """chip.h's names for the layers' sizes and the blob's tables; the layers' own places are in c_source."""
    sh = shapes()
    tables = ("softplus", "log", "quarter", "shared_in", "lands")
    return {
        "ECO_MAGIC": MAGIC,
        "ECO_KINDS": sh["kind1"].outputs,
        "ECO_CHANGES": sh["col_out0"].outputs,
        "ECO_DOES": sh["do1"].outputs,
        "ECO_FATES": sh["fate2"].outputs,
        "ECO_COMES": sh["come1"].outputs,
        "ECO_CONTEXT": ecomodel.CONTEXT,
        "ECO_SHARED": SHARED,
        "ECO_POOLED": sh["glob0"].own - (SHARED - ecomodel.CONTEXT),
        "ECO_WIDTH": ecomodel.WIDTH,
        "ECO_LAYERS": len(LAYERS),
        **{f"ECO_L_{name.upper()}": k for k, name in enumerate(LAYERS)},
        **{f"ECO_OFF_{name.upper()}": layout()[name] for name in tables},
        # m has no shift and the shift no mask: they are the word's two ends
        **{f"ECO_RQ_{k.upper()}": v for k, v in RQ_SHIFTS.items() if v},
        **{f"ECO_RQ_{k.upper()}_MASK": 2 ** RQ_BITS[k] - 1 for k in ("m", "pre", "sat")},
    }


def c_source() -> list[str]:
    """chip.h's layer table (struct eco_layer): offsets in the blob, sizes, and how a row's inputs and outputs lie."""
    off = layout()
    rows = []
    for name, sh in shapes().items():
        at = [off.get(f"{name}_{part}", 0) for part in ("w", "ws", "in", "rq")]
        shared_chunk = chunk(sh, sh.shared_stride) if sh.shares else 0
        row = (
            *at, sh.outputs, sh.own, sh.inputs, sh.step, sh.stride, sh.shared_stride, chunk(sh, sh.stride), shared_chunk,
            sh.taps, int(sh.wide), int(sh.first), int(sh.ends),
        )  # fmt: skip
        rows.append("{" + ", ".join(map(str, row)) + "}")
    return [
        (
            "struct eco_layer { unsigned w, ws, in, rq; unsigned short outputs, own, inputs, step, stride, shared_stride, "
            "chunk, shared_chunk; unsigned char taps, wide, first, ends; };"
        ),
        "static const struct eco_layer eco_layers[] = {" + ", ".join(rows) + "};",
    ]
