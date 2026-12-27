"""The numbers of the model's step and of a new world as chip.h carries them for eco_net.c: tiles.ecointeger's and tiles.ecostart's,
each from the place that defines it."""

from dataclasses import fields

from .. import ecointeger, ecomodel, ecostart, garden, integer
from .. import ecosystem as eco
from ..ecointeger import T1, px, q24


def defines() -> dict[str, int]:
    i = integer
    d = {
        "ECO_THIRDS": eco.THIRDS,
        "ECO_ACTIONS": len(garden.ACTIONS),
        "ECO_ACTION_SEED": garden.ACTIONS.index("SEED"),
        "ECO_SPECIES": eco.SPECIES,
        "ECO_FLYER": eco.FLYER,
        "ECO_LEVELS": ecomodel.LEVELS,
        "ECO_MODES": ecomodel.MODES,
        "ECO_DAY": eco.DAY,
        # the arithmetic
        "ECO_Q": i.Q,
        "ECO_PX": ecointeger.PX,
        "ECO_TQ": ecointeger.TQ,
        "ECO_LQ": i.LQ,
        "ECO_I16": i.I16,
        "ECO_BOUND": i.BOUND,
        "ECO_WIDE": i.WIDE[1],
        "ECO_TABLE_STEP_BITS": i.TABLE_STEP_BITS,
        "ECO_TABLE_LEN": i.TABLE_LEN,
        "ECO_LN2": i.LN2,
        "ECO_RARE": ecointeger.RARE,
        "ECO_QUARTER": len(ecointeger.SINE) // 4,
        # the rule's numbers (tiles.ecointeger): Q24
        "ECO_FROST": q24(eco.FROST),
        "ECO_ROOT": q24(eco.ROOT),
        "ECO_ROOT_RAMP": ecointeger.ROOT_RAMP,
        "ECO_SPROUT": q24(eco.SPROUT),
        "ECO_SEEDLING": q24(garden.SEED_GROWTH),
        "ECO_STUB": q24(eco.STUB),
        "ECO_FAR_X": eco.W * ecointeger.P1,
        "ECO_BITE": q24(ecomodel.BITE),
        "ECO_MEAL": q24(eco.MEAL),
        "ECO_PEACE": q24(eco.PEACE),
        "ECO_BIRTH_COSTS": q24(eco.BIRTH_COSTS),
        "ECO_BORN_WITH": q24(eco.BORN_WITH),
        "ECO_COMES_WITH": q24(eco.COMES_WITH),
        "ECO_HUNGER": round(eco.HUNGER * i.ONE),
        "ECO_FEEDS": ecointeger.FEEDS,
        "ECO_FEEDS_SHIFT": ecointeger.FEEDS_SHIFT,
        # at 2**TQ, and between two sizes
        "ECO_PREY": ecointeger.PREY,
        "ECO_PREDATOR": ecointeger.PREDATOR,
        "ECO_PREY_SLACK": ecointeger.PREY_SLACK,
        "ECO_HUNGER_LEAST": ecointeger.HUNGER_LEAST,
        "ECO_LEAST_SIZE": T1 // 100,
        "ECO_DAY_SWING": ecointeger.DAY_SWING,
        "ECO_DUSK": round(0.6 * T1),
        "ECO_SIGHT": round(eco.SIGHT),
        # px, and px at 2**PX
        "ECO_W": eco.W,
        "ECO_COVER": eco.COVER,
        "ECO_COLUMN_PX": px(eco.COLUMN),
        "ECO_CATCH": px(eco.CATCH),
        "ECO_LAKE_LOW": px(eco.LAKE_LOW),
        "ECO_LAKE_HIGH": px(eco.LAKE_HIGH),
        "ECO_LAKE_REST": px(eco.LAKE_REST),
        "ECO_SEA": eco.SEA,
        "ECO_SEED_REACH": px(garden.SEED_REACH),
        "ECO_ROOM": eco.ROOM,
        # a new world (tiles.ecostart)
        "ECO_COLUMN_W": eco.COLUMN,
        "ECO_NOISE": eco.NOISE,
        "ECO_START_SALT": ecostart.SALT,
        "ECO_START_GROUND": ecostart.GROUND,
        "ECO_START_COLUMN": ecostart.COLUMN,
        "ECO_START_CREATURE": ecostart.CREATURE,
        "ECO_START_SUM": ecostart.SUM,
        "ECO_START_SPANS": ecostart.SPANS,
        "ECO_START_OCTAVES": ecostart.OCTAVES,
        "ECO_START_Q": ecostart.NQ,
        "ECO_START_LEVEL": px(ecostart.LEVEL),
        "ECO_START_RISE": ecostart.RISE,
        "ECO_START_ABOVE": ecostart.ABOVE,
        **{f"ECO_START_KIND{k}": q24(p) for k, p in enumerate(ecostart.KINDS, 2)},
        "ECO_START_GROWN": q24(ecostart.GROWN),
        "ECO_START_MORE": ecostart.MORE,
        "ECO_START_ENERGY": q24(ecostart.ENERGY),
        "ECO_STARTERS": len(ecostart.STARTERS),
    }
    modes = {name: getattr(eco, name) for name in ("GRAZE", "HUNT", "CAUGHT")}
    d.update({f"ECO_{name}": k for name, k in modes.items()})
    # of these the C names only some
    some = {
        "TRAIT": (list(eco.TRAIT), ("size", "hunts", "flies", "sight", "hunger")),
        "C": ([f.name for f in fields(eco.Climate)], ("rain", "warmth", "swing", "cover", "storms", "sea")),
    }  # fmt: skip
    for prefix, (all_of, those) in some.items():
        d.update({f"ECO_{prefix}_{name.upper()}": all_of.index(name) for name in those})
    # where each head's outputs begin
    heads = {
        "CHANGE": ecomodel.COL,
        "DO": ecomodel.DO,
        "FATE": ecomodel.FATE,
        "COME": ecomodel.COME,
    }
    for prefix, outs in heads.items():
        first = {name: k.start if isinstance(k, slice) else k for name, k in outs.items()}
        d.update({f"ECO_{prefix}_{name.upper()}": k for name, k in first.items()})
    return d


def c_source() -> list[str]:
    """The species a new world starts with, a slot each."""
    those = ", ".join(map(str, ecostart.STARTERS))
    return ["static const unsigned char eco_starters[] = {" + those + "};"]
