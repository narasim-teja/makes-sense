"""The web page's files (monitor/web) are what tiles.chip.page writes now: a stale one would show another world than the chip's.

The rule steps the page's own model here, read back from its blob (blob.parameters). MODEL_RUN, if it is set, names the trained run's
folder (tiles.ecolearn) the blob was made from: then the blob is made again and compared."""

import json
import os
from pathlib import Path

import pytest

from tiles.chip import blob, page


def generated(name: str) -> dict:
    return json.loads((page.WEB / f"src/generated/{name}.json").read_text())


def test_the_page_is_held_to_the_rule_as_it_is():
    p = blob.model()
    assert generated("golden") == page.golden(p)
    assert generated("sizes") == page.sizes(p)


def test_the_page_serves_the_blob_of_its_run():
    if "MODEL_RUN" not in os.environ:
        pytest.skip("MODEL_RUN names no trained run")
    assert blob.MODEL.read_bytes() == blob.blob(blob.trained(Path(os.environ["MODEL_RUN"])))
