"""displays/example, the display to copy: through its canvas, ticked and asked as a monitor is, every land is the Python rule's, state
and picture."""

import json
import shutil
import zlib

import example
import numpy as np
import pytest

from tiles import atlas, gait, landscape, live, palette, worlds
from tiles import ecosystem as eco
from tiles.chip import blob, page, reference, state

GOLDEN = json.loads((page.WEB / "src/generated/golden.json").read_text())


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    return example.build(cc, tmp_path_factory.mktemp("example"))


def expected(land: str, buttons: str, ms: int) -> np.ndarray:
    """The picture on a fresh canvas, once the last step's movement is over (H x W x 3)."""
    look = atlas.WORLDS[land]
    cast = [gait.Walker()] * eco.SLOTS
    for s in reference.lived(blob.model(), [eco.BIOMES[land]], buttons):
        cast = gait.step(cast, worlds.beasts(s.creature[0].numpy()), look.skins)
    t = int(reference.start([eco.BIOMES[land]])[0].t[0]) + len(buttons)
    v = worlds.View(
        look, look.land(state.SEED), s.glob[0].numpy(), s.ground[0].numpy(), s.column[0].numpy(), s.creature[0, :, eco.WHO].numpy(),
        cast, *reference.turns(t), t, ms // landscape.FLICKER_MS, landscape.GLIDE_ONE, np.full(eco.COLS, landscape.LANDED),
    )  # fmt: skip
    display = live.Display(example.DISPLAY.codes, palette.world_groups(land))
    ink, colours = worlds.inks(v), worlds.colours(v)
    display.show(ink, colours)
    return live.picture(display, ink, colours)


@pytest.mark.parametrize("land", example.LANDS)
def test_a_land_is_the_rules_to_the_last_bit_and_px(program, land):
    (golden,) = (w["hash"] for w in GOLDEN["worlds"] if w["land"] == land)
    hashed, ms, rgb = example.run(program, land, GOLDEN["buttons"])
    assert hashed == golden
    got = np.frombuffer(rgb, np.uint8).reshape(landscape.H, landscape.W, 3)
    wrong = np.argwhere((got != expected(land, GOLDEN["buttons"], ms)).any(2))
    assert not len(wrong), f"{len(wrong)} px differ, the first at (y, x) {wrong[0]}"


def test_the_picture_is_a_png(tmp_path):
    """Read back by hand: the signature, the size, and the rows."""
    rgb = bytes(range(18))
    data = example.png(rgb, 3, 2)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[16:24] == bytes([0, 0, 0, 3, 0, 0, 0, 2])
    at = data.index(b"IDAT")
    rows = zlib.decompress(data[at + 4 : at + 4 + int.from_bytes(data[at - 4 : at], "big")])
    assert rows == b"\0" + rgb[:9] + b"\0" + rgb[9:]
