"""The M27f's own names in chip.h are read by its own C and the scaler's: one no file reads any more would go stale unseen. (The shared
C's names are held the same way in tiles/tests/test_chip_header.py.)"""

import shutil

import pytest
from tiles.chip import check, header

from hp_m27f import display, far


def test_every_name_of_ours_is_read_by_some_c_file(tmp_path):
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    include = list(dict.fromkeys(f.parent for f in far.FILES)) + [far.CPU]
    stale = check.unread(far.chip_header(), far.FILES, include, tmp_path, cc)
    assert not stale - header.defines(display.DISPLAY).keys()
