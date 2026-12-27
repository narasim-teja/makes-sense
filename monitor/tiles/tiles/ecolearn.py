"""Teaching the model (tiles.ecomodel) the worlds' rule (tiles.ecosystem), online: two pools of worlds step side by side, one under the teacher,
which is never reset, so it reaches whatever its years bring, and one the student runs alone, its decisions drawn as on the
chip, from the teacher's states and for a horizon that grows. The teacher labels every state either reaches (its step from
there, under the same button and draws). The newest go in a ring; batches draw the steps with an event more often, and
weigh them down by as much, so a weighted mean is the data's own. What is kept, and what runs the student's worlds, is a
running mean of the weights (Config.mean): the last batches' noise would be a bias in a slow rate.

For its last part (Config.rounds) it trains with the chip's rounding (ecomodel.Rounded): ranges are watched for a while
before, then held.

Biomes come from ecosystem.training_biome: the four named ones and what lies between, never near ecosystem.HILLS.

    uv run python -m tiles.ecolearn OUT --steps 40000

OUT gets student.pt (every 4000 steps and at the end), log.json and a copy of the code that made them.
"""

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

from . import ecointeger, ecoloss, ecomodel, garden
from . import ecosystem as eco

SEEDS = 1 << 31  # training's lands are of seeds under this


@dataclass
class Config:
    worlds: int = 256  # in each pool
    steps: int = 24000  # of both pools
    fits: int = 2  # batches a step
    batch: int = 1024
    ring: int = 120_000
    warm: int = 3000  # steps before the student runs worlds of its own
    horizon: int = 600  # the longest it runs one before it starts again from the teacher's
    rare: float = 0.25
    lr: float = 2e-3
    rounds: float = (
        0.65  # the share of the steps after which it computes in the chip's integers (1: never)
    )
    watch: int = 500  # steps before that over which the layers' ranges are taken
    mean: float = 0.999  # of the running mean of the weights, a batch
    seed: int = 0

    @property
    def begins(self) -> int:
        """The step from which it computes in the chip's integers."""
        return int(self.rounds * self.steps)

    def __post_init__(self):
        if not 0 < self.rounds <= 1:
            raise ValueError("rounds is a share of the steps, over 0 and at most 1")
        if self.begins < self.steps and not 0 < self.watch <= self.begins:
            raise ValueError(
                f"the layers' ranges are watched for {self.watch} steps before the rounding, which begins at step {self.begins} "
                f"({self.rounds} of {self.steps}): give at least {math.ceil(max(self.watch, 1) / self.rounds)} steps, or a watch "
                f"of 1 to {self.begins}"
            )


class Buttons:
    """A press now and then in every world: 1-40 steps between idle stretches of 10-600."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.rng, self.now, self.left = rng, np.zeros(n, int), rng.integers(10, 600, n)

    def next(self) -> np.ndarray:
        self.left -= 1
        for i in np.nonzero(self.left < 0)[0]:
            idle = self.now[i] == 0
            self.now[i] = self.rng.integers(1, len(garden.ACTIONS)) if idle else 0
            self.left[i] = self.rng.integers(1, 41) if idle else self.rng.integers(10, 600)
        return self.now.copy()


def worlds(n: int, rng: np.random.Generator) -> eco.Worlds:
    seeds = rng.integers(0, SEEDS, n)
    return eco.new(seeds, [eco.training_biome(rng) for _ in range(n)])


def copy_into(w: eco.Worlds, i: np.ndarray, src: eco.Worlds) -> None:
    for f in fields(eco.Worlds):
        getattr(w, f.name)[i] = getattr(src, f.name)[i]


class Ring:
    """The last `size` samples, on the training device, and which of them held an event."""

    def __init__(self, size: int):
        self.size, self.n, self.at = size, 0, 0
        self.store: list[torch.Tensor] = []
        self.rare = np.zeros(size, bool)

    def add(self, s: ecomodel.State, y: ecoloss.Targets) -> None:
        parts = [getattr(o, f.name) for o in (s, y) for f in fields(o)]
        if not self.store:
            self.store = [
                torch.zeros(self.size, *p.shape[1:], dtype=p.dtype, device=p.device) for p in parts
            ]
        k = len(parts[0])
        idx = (self.at + np.arange(k)) % self.size
        where = torch.as_tensor(idx, device=parts[0].device)
        for kept, p in zip(self.store, parts, strict=True):
            kept[where] = p
        self.rare[idx] = (
            ((y.fate > 0.5).flatten(1).any(1) | (y.come[..., 0] > 0).any(1)).cpu().numpy()
        )
        self.at, self.n = (self.at + k) % self.size, min(self.size, self.n + k)

    def draw(self, rng, n: int, share: float):
        rare = np.nonzero(self.rare[: self.n])[0]
        k = round(share * n) if len(rare) else 0
        idx = np.concatenate(
            [rng.choice(rare, k) if k else np.zeros(0, int), rng.integers(0, self.n, n - k)]
        )
        here = (1 - k / n) / self.n + self.rare[idx] * (k / n / max(1, len(rare)))
        at = torch.as_tensor(idx, device=self.store[0].device)
        got = [p[at] for p in self.store]
        cut = len(fields(ecomodel.State))
        weight = torch.as_tensor(1 / self.n / here, dtype=torch.float32, device=at.device)
        return ecomodel.State(*got[:cut]), ecoloss.Targets(*got[cut:]), weight


def draws(rng, n: int, device) -> torch.Tensor:
    return torch.as_tensor(
        rng.random((n, eco.SLOTS + eco.COLS, 6)), dtype=torch.float32, device=device
    )


def best_device() -> str:
    """The fastest torch has here."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(cfg: Config, out: Path, device: str | None = None) -> ecomodel.Student:
    device = device or best_device()
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    taught = worlds(cfg.worlds, rng)
    press, own_press = Buttons(cfg.worlds, rng), Buttons(cfg.worlds, rng)
    for _ in range(eco.DAY):  # past the start states
        eco.step(taught, press.next())
    m = ecomodel.Student(ecomodel.State.of(taught, press.now)).to(device)
    kept = copy.deepcopy(m).eval()
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=1e-4)
    ring, own, age = Ring(cfg.ring), copy.deepcopy(taught), np.zeros(cfg.worlds, int)
    log, t0 = [], time.time()
    for i in range(cfg.steps):
        if i == cfg.begins - cfg.watch:
            m.rounded("watching", True)
        if i == cfg.begins:
            for slow, now in zip(kept.buffers(), m.buffers(), strict=True):
                slow.copy_(now)
            for model in (m, kept):
                model.rounded("watching", False)
                ecointeger.align(model, ecomodel.State.of(taught, press.now))
                model.rounded("rounding", True)
        a = press.next()
        s = ecomodel.State.of(taught, a, device)
        ring.add(s, ecoloss.Targets.of(taught, eco.step(taught, a), device))
        if i >= cfg.warm:
            longest = 20 + (cfg.horizon - 20) * min(1.0, (i - cfg.warm) / (0.5 * cfg.steps))
            over = (
                np.nonzero(age >= longest * (0.5 + 0.5 * rng.random(cfg.worlds)))[0]
                if i > cfg.warm
                else np.arange(cfg.worlds)
            )
            copy_into(own, over, taught)
            age[over] = 0
            b = own_press.next()
            s = ecomodel.State.of(own, b, device)
            right = copy.deepcopy(own)
            ring.add(s, ecoloss.Targets.of(right, eco.step(right, b), device))
            kept.step(s, draws(rng, cfg.worlds, device)).write(own)
            own.t = own.t + 1
            age += 1
        lr = (
            cfg.lr
            * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * i / cfg.steps)))
            * min(1, (i + 1) / 300)
        )
        for group in opt.param_groups:
            group["lr"] = lr
        for _ in range(cfg.fits):
            v, parts = ecoloss.loss(m, *ring.draw(rng, cfg.batch, cfg.rare))
            opt.zero_grad()
            v.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for slow, now in zip(kept.parameters(), m.parameters(), strict=True):
                    slow.lerp_(now, 1 - min(cfg.mean, (i + 1) / (i + 10)))
        if (i + 1) % 500 == 0:
            entry = {
                "step": i + 1,
                "s": round(time.time() - t0),
                "loss": round(float(v.detach()), 3),
                **{k: round(x, 4) for k, x in parts.items()},
            }
            log.append(entry)
            print(json.dumps(entry), flush=True)
        if (i + 1) % 4000 == 0 or i + 1 == cfg.steps:
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg.__dict__, "state": kept.state_dict()}, out / "student.pt")
    code = out / "code"
    code.mkdir(exist_ok=True)
    for name in ("ecosystem.py", "ecomodel.py", "ecoloss.py", "ecolearn.py"):
        (code / name).write_text((Path(__file__).parent / name).read_text())
    (out / "log.json").write_text(json.dumps(log, indent=1))
    return kept


def load(path: Path) -> ecomodel.Student:
    """A trained student, computing in the chip's integers if it was trained to."""
    w = eco.new([0], [eco.HILLS])
    m = ecomodel.Student(ecomodel.State.of(w, np.zeros(1, int)))
    m.load_state_dict(torch.load(path / "student.pt", map_location="cpu")["state"])
    if m.col1.top.any():
        ecointeger.align(m, ecomodel.State.of(w, np.zeros(1, int)))
        m.rounded("rounding", True)
    return m.eval()


def options(argv: list[str] | None = None) -> tuple[Path, str, Config]:
    """The command line: where a run goes, the device, and a Config with every field as an option."""
    a = argparse.ArgumentParser(
        prog="python -m tiles.ecolearn", description="Train the model on worlds made as it learns."
    )
    a.add_argument("out", type=Path, help="the run's folder")
    a.add_argument(
        "--device", default=best_device(), help="torch's name for it (default here: %(default)s)"
    )
    for f in fields(Config):
        a.add_argument(f"--{f.name}", type=f.type, default=f.default, help="default: %(default)s")
    args = vars(a.parse_args(argv))
    out, device = args.pop("out"), args.pop("device")
    try:
        return out, device, Config(**args)
    except ValueError as e:
        a.error(str(e))


def main() -> None:
    out, device, cfg = options()
    print(cfg, flush=True)
    train(cfg, out, device)


if __name__ == "__main__":
    main()
