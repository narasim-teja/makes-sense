"""chip.h, for a display that is only memory: what the shared C, the page's and the tests' read, and nothing else."""

import re
import shutil
from pathlib import Path

import pytest

from tiles.chip import check, header, host, page

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parents[1] / "displays/example"
UNITS = [
    *(header.SOURCE / f for f in host.SHARED),
    *host.MEMORY,
    *sorted((page.WEB / "wasm").glob("*.c")),
    *sorted(HERE.glob("*.c")),
    *sorted(EXAMPLE.glob("*.c")),
]


def test_every_name_is_read_by_some_c_file(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    text = (
        host.chip_header() + "#define NO_FILE_READS_THIS 1\n"
    )  # the check must see one that is stale
    assert len(check.names(text)) > 400
    stale = check.unread(text, UNITS, (header.SOURCE, host.HERE), tmp_path, cc)
    assert stale == {"NO_FILE_READS_THIS"}, f"no C file reads {sorted(stale)}"


def test_every_table_is_read_by_some_c_file():
    text = host.chip_header()
    tables = set(re.findall(r"^(?:extern )?(?:static )?const .*?(\w+)\[", text, re.MULTILINE))
    c = "\n".join(f.read_text() for f in [*UNITS, *header.SOURCE.glob("*.h")])
    assert len(tables) > 20
    assert not {t for t in tables if not re.search(rf"\b{t}\b", c)}


def test_a_name_may_mean_one_thing():
    with pytest.raises(ValueError, match="ECO_Q"):
        header.written(host.DISPLAY, {"ECO_Q": 1})
