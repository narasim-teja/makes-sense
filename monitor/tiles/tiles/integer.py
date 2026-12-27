"""Integer arithmetic for a trained network, as a chip without a divider or floats to spare computes it: the numbers a layer
is given, its weights and requantisation, and a decision drawn from logits. tiles.ecointeger builds the model of these, and
tiles/c/net_arith.h is the same arithmetic in C.

- **State**: every value in 32 bits; shares at 2**Q a unit (Q = 24), and numbers held within +-BOUND, so that the sum of
  two never leaves 32 bits.
- **A layer that reads features** reads 16 bits. Each feature is computed exactly in its natural fixed point (a `Group`:
  integers, the real value of one unit, and the largest magnitude the feature can take) and shifted so that its largest
  magnitude is about 2**14; its unit is folded into the weights, so no feature needs a division.
- **Hidden activations**: 8 bits, 0-255 after a ReLU, a scale a channel.
- **Weights**: int8, or int16 in a wide layer, one scale an output row. Every output is requantised as ((acc >> pre,
  rounded) * m + b + 2**(shift-1)) >> shift, clamped; pre, m and shift per output, chosen so no product leaves 32 bits for
  any input.
- **Outputs**: changes straight in the state's units; logits in nats at 2**LQ.
- **Decisions**: a class drawn by a uniform draw, in the log domain, from two tables (log(1 + e**-d) and the log of a
  mantissa), so an event of probability 1e-6 still fires at its rate.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import dynamics

Q = 24
ONE = 1 << Q
LQ = 16  # logits and logs: nats at 2**LQ
BOUND = (1 << 30) - 1
I16 = 32767
FEATURE_TOP = (
    1 << 14
)  # where a first-layer feature's largest magnitude lands (int16 leaves twice that)
M_BITS = 15  # a requantisation's multiplier: 2**14 <= m < 2**15 where 32 bits allow
HEADROOM = 1 << 28  # left free under 32 bits in a requantisation's sum
HIDDEN_U8 = (0, 255)
WIDE = (-(BOUND >> 1), BOUND >> 1)  # changes and logits: two of them add within BOUND
# the tables: log(1 + e**-d) at 2**-TABLE_STEP_BITS nat a step, to TABLE_LEN steps (16 nats, past which it is under the last
# bit); log(1 + j / 256) for a mantissa's top 8 bits
TABLE_STEP_BITS = 6
TABLE_LEN = 1024
LN2 = round(math.log(2) * 2**LQ)


def _table(f, n, step):
    return np.array([round(f(j * step)) for j in range(n + 1)], np.int64)


SOFTPLUS = _table(lambda d: math.log1p(math.exp(-d)) * 2**LQ, TABLE_LEN, 2.0**-TABLE_STEP_BITS)
LOG_MANTISSA = _table(lambda f: math.log1p(f) * 2**LQ, 256, 1 / 256)


# ---------------------------------------------------------------- integer arithmetic, as the C does it


def round_shift(x: torch.Tensor, r) -> torch.Tensor:
    """x * 2**-r rounded half up for r > 0 (an arithmetic shift), x * 2**-r exactly for r <= 0."""
    r = torch.as_tensor(r, dtype=torch.int64)
    up, down = (-r).clamp(min=0), r.clamp(min=0)
    return ((x << up) + ((1 << down) >> 1)) >> down


def lookup(table: np.ndarray, d: torch.Tensor, step_bits: int) -> torch.Tensor:
    """table at d (>= 0, in units of 2**-step_bits steps), linearly interpolated; 0 past the end."""
    t = torch.as_tensor(table)
    j = d >> step_bits
    inside = j < len(table) - 1
    jj = j.clamp(max=len(table) - 2)
    lo, hi = t[jj], t[jj + 1]
    v = lo + (((hi - lo) * (d & ((1 << step_bits) - 1))) >> step_bits)
    return torch.where(inside, v, torch.zeros_like(v))


def softplus_neg(d: torch.Tensor) -> torch.Tensor:
    """log(1 + e**-d) at 2**LQ for d >= 0 at 2**LQ."""
    return lookup(SOFTPLUS, d, LQ - TABLE_STEP_BITS)


def lse2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.maximum(a, b) + softplus_neg((a - b).abs())


def ilog(u: torch.Tensor) -> torch.Tensor:
    """log(u / 2**24) at 2**LQ for integers 1 <= u <= 2**24 (u = 0: -BOUND)."""
    v = u.clamp(min=1)
    n = torch.floor(torch.log2(v.double())).long()  # exact for integers below 2**53
    mant = torch.where(n <= 23, v << (23 - n).clamp(min=0), v >> (n - 23).clamp(min=0))
    j = (mant >> 15) - 256
    t = torch.as_tensor(LOG_MANTISSA)
    lo, hi = t[j], t[(j + 1).clamp(max=256)]
    frac = lo + (((hi - lo) * (mant & 0x7FFF)) >> 15)
    return torch.where(u > 0, (n - 24) * LN2 + frac, torch.full_like(u, -BOUND))


def decide(z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """The class a draw u (24-bit integers, ...) picks from logits z (... x K, at 2**LQ): the first k whose
    cumulative probability reaches u / 2**24 (ecomodel.choose has the same in floats). Each comparison is made in
    the log domain on the smaller side (P(<= k) against u, or P(> k) against 1 - u), so rare classes keep their
    rates."""
    k_n = z.shape[-1]
    prefix = [z[..., 0]]
    for k in range(1, k_n):
        prefix.append(lse2(prefix[-1], z[..., k]))
    suffix = [z[..., k_n - 1]]
    for k in range(k_n - 2, -1, -1):
        suffix.insert(0, lse2(z[..., k], suffix[0]))
    log_u, log_1u = ilog(u), ilog(ONE - u)
    cls = torch.zeros_like(u)
    going = torch.ones_like(u, dtype=torch.bool)
    for k in range(k_n - 1):
        a, b = prefix[k], suffix[k + 1]
        d = (a - b).abs()
        tail = -d - softplus_neg(d)  # log of the smaller side's probability
        below = torch.where(a <= b, tail < log_u, tail > log_1u)  # P(<= k) < u
        going = going & below
        cls = cls + going.long()
    return cls


# ---------------------------------------------------------------- layers


@dataclass
class Requant:
    """Per output: the accumulator shifted right by pre (rounded) and held within +-2**sat, times m, plus b, shifted
    right by shift (rounded), within [lo, hi]."""

    m: np.ndarray
    pre: np.ndarray
    sat: np.ndarray
    shift: np.ndarray
    b: np.ndarray
    lo: int
    hi: int

    def __call__(self, acc: torch.Tensor) -> torch.Tensor:
        return self.after(round_shift(acc, torch.as_tensor(self.pre, dtype=torch.int64)))

    def after(self, a: torch.Tensor) -> torch.Tensor:
        """The rest, from the pre-shifted accumulator."""
        t = lambda v: torch.as_tensor(v, dtype=torch.int64)
        top = 1 << t(self.sat)
        a = torch.maximum(torch.minimum(a, top), -top)
        return round_shift(a * t(self.m) + t(self.b), t(self.shift)).clamp(self.lo, self.hi)

    @staticmethod
    def fit(
        mult: np.ndarray, bias: np.ndarray, bound: np.ndarray, lo: int, hi: int, min_pre: int = 0
    ) -> "Requant":
        """The requantisation of real multipliers (accumulator units to output units) and biases (output units), for
        accumulators within +-bound. Per output, the pre-shift and shift that give the largest multiplier below
        2**M_BITS (at least 2**(M_BITS-1) where 32 bits allow). The pre-shifted accumulator saturates at the power of
        two past which the output is at its limit anyway (or past its bound), so no product leaves 32 bits."""
        n = len(mult)
        m, pre, sat, shift, b = (np.zeros(n, np.int64) for _ in range(5))
        out = max(abs(lo), abs(hi))
        for o in range(n):
            assert 0 < bound[o] < 2**31 or min_pre, "an accumulator leaves 32 bits"
            best = None
            for p in range(min_pre, 40):
                reach = ((int(bound[o]) + (1 << p >> 1)) >> p) + 1
                if mult[o] > 0:
                    reach = min(reach, math.ceil((out + abs(bias[o])) / (mult[o] * 2**p)) + 1)
                k = min(30, max(0, math.ceil(math.log2(reach + 1))))  # 1 << k stays a 32-bit int
                for s in range(31):
                    mm, bb = round(mult[o] * 2 ** (p + s)), round(bias[o] * 2**s)
                    if mm >= 2**M_BITS or (mm << k) + abs(bb) + 2**s >= 2**31 - HEADROOM:
                        break
                    if best is None or mm > best[0]:
                        best = (mm, p, k, s, bb)
                if best is not None and (best[0] >= 2 ** (M_BITS - 1) or mult[o] == 0):
                    break
            if best is None:
                raise ValueError(f"no requantisation for output {o} (multiplier {mult[o]:.3g})")
            m[o], pre[o], sat[o], shift[o], b[o] = best
        return Requant(m, pre, sat, shift, b, lo, hi)


@dataclass
class Layer:
    """Weights (O x I; a convolution's taps side by side, tap-major) and the requantisation of each output; a first
    layer also has the shift of each input (to its int16). Weights are int8, or int16 in a wide layer (the
    small ones whose rounding would bias the slow parts of the world: ecomodel.Rounded). A wide layer reading 16-bit inputs sums
    its weights' high bytes (signed) and low bytes (unsigned) apart, each inside 32 bits, and adds the two after
    the pre-shift: (hi >> (pre - 8)) + (lo >> pre), each rounded."""

    w: np.ndarray
    rq: Requant
    in_shift: np.ndarray | None = None

    @property
    def split(self) -> bool:
        return self.w.dtype == np.int16 and self.in_shift is not None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_shift is not None:
            x = round_shift(x, torch.as_tensor(self.in_shift)).clamp(-I16, I16)
        dot = lambda w: (x.double() @ torch.as_tensor(w, dtype=torch.float64).T).round().long()
        w = self.w.astype(np.int64)
        if not self.split:
            return self.rq(dot(w))
        return self.rq.after(
            round_shift(dot(w >> 8), torch.as_tensor(self.rq.pre - 8))
            + round_shift(dot(w & 255), torch.as_tensor(self.rq.pre))
        )


@dataclass
class Group:
    """Features as integers (... x n), the real value of one unit, and the largest magnitude each can take (real)."""

    x: torch.Tensor
    unit: np.ndarray
    top: np.ndarray

    @staticmethod
    def of(x: torch.Tensor, unit, top) -> "Group":
        n = x.shape[-1]
        return Group(
            x,
            np.broadcast_to(np.asarray(unit, float), n).copy(),
            np.broadcast_to(np.asarray(top, float), n).copy(),
        )


def cat(groups: list[Group]) -> Group:
    lead = torch.broadcast_shapes(*(g.x.shape[:-1] for g in groups))
    return Group(
        torch.cat([g.x.expand(*lead, -1) for g in groups], -1),
        np.concatenate([g.unit for g in groups]),
        np.concatenate([g.top for g in groups]),
    )


def fine(v: torch.Tensor) -> Group:
    """dynamics.fine of a Q24 value: v, 16 v and 256 v clipped to [0, 1], each as a clipped v (16 and 256 in its unit)."""
    return cat(
        [
            Group.of(v[..., None], 2.0**-Q, 1),
            Group.of(v.clamp(0, ONE >> 4)[..., None], 2.0 ** -(Q - 4), 1),
            Group.of(v.clamp(0, ONE >> 8)[..., None], 2.0 ** -(Q - 8), 1),
        ]
    )


def noise(u: torch.Tensor) -> Group:
    """dynamics.encode_noise of 24-bit draws: u, then log(u) / LOG_SCALE (u at least 1)."""
    log_u = ilog(u.clamp(min=1))
    top_log = 24 * math.log(2) / dynamics.LOG_SCALE
    return cat([Group.of(u, 2.0**-Q, 1), Group.of(log_u, 2.0**-LQ / dynamics.LOG_SCALE, top_log)])


def hidden(x: torch.Tensor, unit: np.ndarray) -> Group:
    """Hidden activations read beside features: their unit, their 8-bit range."""
    return Group.of(x, unit, unit * 255)


# ---------------------------------------------------------------- quantising a trained student


def _quant(w, bias, unit_in, xmax, out_unit, out_range, in_shift=None, wide=False) -> Layer:
    """One layer: real weights (O x I) with each input's unit folded in, int8 (int16 if wide) per row, and its
    requantisation."""
    top = I16 if wide else 127
    wp = w * unit_in[None]
    sw = np.abs(wp).max(1) / top
    sw[sw == 0] = 1.0
    wq = np.clip(np.round(wp / sw[:, None]), -top, top).astype(np.int64)
    xm = np.broadcast_to(xmax, wq.shape[1])
    split = wide and in_shift is not None
    if split:
        hi, lo = (np.abs(wq >> 8) * xm).sum(1), ((wq & 255) * xm).sum(1)
        assert (hi < 2**31).all() and (lo < 2**31).all(), "a byte plane's sum leaves 32 bits"
        bound = 256 * hi + lo
    else:
        bound = (np.abs(wq) * xm).sum(1)
    bound = np.maximum(bound, 1)
    out_unit = np.broadcast_to(np.asarray(out_unit, float), len(w))
    rq = Requant.fit(sw / out_unit, bias / out_unit, bound, *out_range, min_pre=8 if split else 0)
    dtype = np.int16 if wide else np.int8
    return Layer(wq.astype(dtype), rq, None if in_shift is None else in_shift.astype(np.int64))


def feature_shifts(g: Group) -> np.ndarray:
    """The shift of each feature that brings its largest magnitude to about FEATURE_TOP."""
    return np.ceil(np.log2(g.top / g.unit / FEATURE_TOP) - 1e-9).astype(np.int64)


def _first(w, bias, g: Group, out_unit, out_range, wide=False) -> Layer:
    """A first layer: its features in 16 bits (feature_shifts)."""
    r = feature_shifts(g)
    return _quant(w, bias, g.unit * 2.0**r, I16, out_unit, out_range, r, wide)
