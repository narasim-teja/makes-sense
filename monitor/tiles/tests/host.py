"""The shared C built for the computer the tests run on, stopping at any signed sum or shift that leaves 32 bits."""

import shutil
from pathlib import Path

import pytest

from tiles.chip import host

HERE = Path(__file__).resolve().parent


def built(
    d: Path, main: str, *files: str, optimise: str = "-O1", sanitize: str = "undefined"
) -> Path:
    """tests/`main` with the shared C's `files`, against chip.h as it is now; skips where there is no C compiler."""
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    flags = (optimise, f"-fsanitize={sanitize}", "-fno-sanitize-recover=all")
    return host.compiled(cc, d, [HERE / main], files, flags=flags)
