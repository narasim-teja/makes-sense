"""Write what the web page needs: the model, the C's constants, and what the page's tests hold it to.

    uv run python -m tiles.chip.page          # from the model the page already serves
    uv run python -m tiles.chip.page RUN      # from a trained run's folder (tiles.ecolearn)

Writes ../web/wasm/chip.h, the constants the C is built with (web/wasm/build.sh), and ../web/src/generated: golden.json,
where the Python rule stands after some steps, and sizes.json, what the page states about the model. From a run it writes
../web/public/model.bin first, the very blob the monitor holds.

The page is a display like any other, but everything it needs of Python is here in one command, for monitor/web is JavaScript and has
no Python of its own; and the model it serves is the one every display takes (tiles.chip.blob.MODEL).
"""

import argparse
import json
from pathlib import Path

from .. import canvas, ecointeger
from .. import ecosystem as eco
from . import blob, host, reference
from .program import STEP_MS

WEB = Path(__file__).resolve().parents[3] / "web"
BUTTONS = "0" * 40 + "1" * 20 + "0" * 10 + "2" * 20 + "3" * 20 + "0" * 10 + "4" * 20 + "0" * 40


def _weights(p: ecointeger.Params) -> int:
    return sum(layer.w.size for layer in p.layers.values())


def golden(p: ecointeger.Params) -> dict:
    """The hash of each land's state (c/eco_net.c, eco_hash) after BUTTONS, by the Python rule."""
    last = reference.played(p, list(eco.BIOMES.values()), BUTTONS)[-1]
    worlds = [
        {"land": name, "hash": canvas.fnv(words)}
        for name, words in zip(eco.BIOMES, last.tolist(), strict=True)
    ]
    return {"buttons": BUTTONS, "worlds": worlds, "weights": _weights(p)}


def sizes(p: ecointeger.Params) -> dict:
    return {
        "parameters": _weights(p) + sum(len(layer.rq.b) for layer in p.layers.values()),
        "stepMs": STEP_MS,
        "stepsPerSecond": 1000 // STEP_MS,
    }


def write(run: Path | None = None) -> None:
    if run is not None:
        blob.MODEL.write_bytes(blob.blob(blob.trained(run)))
    p = blob.model()
    generated = WEB / "src/generated"
    generated.mkdir(parents=True, exist_ok=True)
    (WEB / "wasm/chip.h").write_text(host.chip_header())
    for name, facts in (("golden", golden(p)), ("sizes", sizes(p))):
        (generated / f"{name}.json").write_text(json.dumps(facts, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, nargs="?", help="a trained run's folder")
    write(parser.parse_args().run)
