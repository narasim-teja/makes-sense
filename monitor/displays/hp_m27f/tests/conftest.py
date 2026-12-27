"""Shared fixtures. Any test that uses `dump` or `image` skips when the dump
is absent (it is HP's firmware, so it is not in the repository; see
hp_m27f/image.py)."""

import pytest
from on_stub import FREE_FLASH, MARK

from hp_m27f import Image, patch
from hp_m27f.image import DUMP


@pytest.fixture(scope="session")
def dump() -> bytes:
    if not DUMP.exists():
        pytest.skip("firmware dump not present")
    return DUMP.read_bytes()


@pytest.fixture(scope="session")
def image(dump) -> Image:
    return Image(dump)


@pytest.fixture(scope="session")
def patched(dump) -> bytes:
    """The dump with the stub in it, and a few bytes where the far image would be."""
    return patch.patched(dump, data=[(FREE_FLASH, MARK)])
