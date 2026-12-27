"""What the student is taught (Targets, the teacher's own step), and how far it is from it (loss)."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import ecomodel, garden
from . import ecosystem as eco


@dataclass
class Targets:
    """The teacher's step from a State: what the student is taught."""

    glob: torch.Tensor
    column: torch.Tensor  # before the bites
    acts: torch.Tensor  # B x SLOTS x (mode, heading left, x, energy, bite)
    fate: torch.Tensor  # B x SLOTS x (caught, gone, parent)
    come: torch.Tensor  # B x SLOTS x (species + 1 or 0, heading left)

    @staticmethod
    def of(w: eco.Worlds, e: dict, device="cpu") -> "Targets":
        """w after the step, and what it answered."""
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        left = e["direction"] < 0
        return Targets(
            t(np.stack([w.rain, w.wind, w.warmth, w.water / garden.H], 1)), t(e["column"]),
            t(np.stack([e["mode"], left, e["x"], e["energy"], e["bite"]], -1)),
            t(np.stack([e["caught"], e["starved"] | e["left"], e["parent"]], -1)),
            t(np.stack([np.where(e["arrived"], e["who"] + 1, 0), left], -1)),
        )  # fmt: skip


def loss(
    m: ecomodel.Student, s: ecomodel.State, y: Targets, weight: torch.Tensor
) -> tuple[torch.Tensor, dict]:
    """The student's loss on a batch, each sample counting its weight."""
    o = m(s)
    se: ecomodel.Senses = o["senses"]
    each = lambda a: weight.reshape(-1, *[1] * (a.dim() - 1)).expand(a.shape)

    def hub(pred, target, mask):
        err = F.smooth_l1_loss(pred, target, reduction="none")
        w = each(err) * mask
        return (err * w).sum() / w.sum().clamp_min(1e-6)

    def classes(logits, target, mask, rare):
        ce = F.cross_entropy(logits.flatten(0, -2), target.flatten().long(), reduction="none").view(
            target.shape
        )
        w = each(ce) * mask * (1 + rare)
        return (ce * w).sum() / w.sum().clamp_min(1e-6)

    c, c1 = s.column, y.column
    mine = ecomodel.moves(s)
    kind0, kind1 = c[..., eco.KIND].round(), c1[..., eco.KIND].round()
    stays = mine & (kind0 > 0) & (kind1 > 0)
    order = [eco.MOIST, eco.SNOW, eco.GROWTH, eco.HEALTH]
    change = (c1 - c)[..., order] / m.scale_col
    # a value the teacher clipped at 0 or 1 asks no more of the student than to pass the bound
    at_low, at_high = c1[..., order] <= 1e-6, c1[..., order] >= 1 - 1e-6
    pred = o["col"]
    pred = torch.where(
        at_low, torch.maximum(pred, change), torch.where(at_high, torch.minimum(pred, change), pred)
    )
    # the plant's own next growth and health, dead or not (a dead one's are written 0: what the change led to is lost, so
    # the student's own stand in for them)
    own = (c[..., [eco.GROWTH, eco.HEALTH]] + pred[..., 2:].detach() * m.scale_col[2:]).clamp(0, 1)
    grown = torch.where(stays[..., None], c1[..., [eco.GROWTH, eco.HEALTH]], own)
    glob_change = (y.glob - s.glob) / m.scale_glob
    unit = torch.tensor([True, False, True, False], device=c.device)
    g = o["glob"]
    g = torch.where(
        unit & (y.glob <= 1e-6),
        torch.maximum(g, glob_change),
        torch.where(unit & (y.glob >= 1 - 1e-6), torch.minimum(g, glob_change), g),
    )
    alive = se.alive
    mode, left, x1, e1, bite = y.acts.unbind(-1)
    do = o["do"]
    e0 = (s.creature[..., eco.ENERGY] + eco.MEAL * se.meal).clamp(max=1)
    fate = m.fates(s, o, x1, e1, mode.long())
    events = y.fate
    free = ~(s.creature[..., eco.ALIVE] > 0.5)
    arrives = y.come[..., 0]
    parts = {
        "glob": 10 * hub(g, glob_change, torch.ones_like(g)),
        "soil": hub(pred[..., :2], change[..., :2], mine[..., None]),
        "plant": hub(pred[..., 2:], change[..., 2:], stays[..., None]),
        "kind": classes(
            m.kinds(o, s, grown[..., 0], grown[..., 1]),
            kind1,
            mine,
            ecomodel.RARE * (kind0 != kind1),
        ),
        "mode": classes(do[..., ecomodel.DO["mode"]], mode.clamp(max=3), alive, 0.0),
        "turn": classes(do[..., ecomodel.DO["turn"]], left, alive, 0.0),
        "move": 4
        * hub(do[..., ecomodel.DO["move"]] * 4, (x1 - s.creature[..., eco.X]) / eco.RUN * 4, alive),
        "spend": hub(
            do[..., ecomodel.DO["spend"]],
            (e1 - e0 - bite * eco.FEEDS) / ecomodel.spends(se),
            alive & (e1 < 1 - 1e-6),
        ),
        "bite": hub(
            do[..., ecomodel.DO["bite"]] * 4, bite / ecomodel.BITE * 4, alive & (mode == eco.GRAZE)
        ),
        **{
            name: classes(
                fate[..., ecomodel.FATE[name]],
                events[..., k],
                alive,
                ecomodel.RARE * events[..., k],
            )
            for k, name in enumerate(ecomodel.FATE)
        },
        "come": classes(
            o["come"][..., ecomodel.COME["who"]], arrives, free, ecomodel.RARE * (arrives > 0)
        ),
        "side": classes(
            o["come"][..., ecomodel.COME["side"]], y.come[..., 1], free & (arrives > 0), 0.0
        ),
    }
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}
