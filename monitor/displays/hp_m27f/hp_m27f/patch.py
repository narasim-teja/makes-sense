"""The patch: the firmware as it was but for a few calls, which now pass through our code.

- **The loop hooks** (`firmware.HOOKS`). The main loop (0x231DC) calls the power state machine `TARGET` (0x13097) from two
  places, and every pass of the loop goes through one of them (`tests/test_patch.py` checks this on the loop's control flow).
  Those two calls are all of `TARGET`'s callers. They now call the stub (hp_m27f.stub), which ends in a jump to `TARGET`: it
  still runs, and returns to the original caller. So the stub runs on every pass, whatever the picture, input or menu is doing.
- **The keys and fonts hooks**. The firmware's five calls of its key poll and its five selections of a font port go through two
  short routines in the stub's sector.
- **Where they go.** `stub.STUB` (0x3000) is in the zero fill between the exception vectors (0x100-0xEC3) and the main code (from
  0x4000). The CPU runs code on both sides of it, so this flash is mapped for instruction fetch. No instruction refers to the
  sector, and its whole 4 KB (file 0x9000-0x9FFF) is zero.
- **The far image and the model's blob** go in erased flash past the firmware's image.

`patched` refuses a flash that is not the firmware this was built for. Nothing here writes a monitor: `write_patched` writes a new
file. A flash that holds it is undone by writing the dump back.
"""

import hashlib
from pathlib import Path

from aeon import assemble

from . import stub
from .firmware import FIRMWARE, HOOKS
from .image import CODE, LOAD_OFFSET, VECTORS, image_end

FLASH_SIZE = 1 << 20  # the GD25Q80; flashrom wants a full-chip image
SECTOR = 0x1000  # its erase unit


def retargeted(hook: int) -> bytes:
    """The call at `hook` re-encoded to call the stub instead of TARGET."""
    return assemble(f"bg.jal {stub.STUB:#x}", base=hook)


def changes(code: bytes) -> list[tuple[int, bytes]]:
    """The (file offset, new bytes) edits the patch makes: the main loop's calls retargeted to the stub, each hook's
    calls retargeted to its routine, then the stub's `code`."""
    edits = [(s + LOAD_OFFSET, retargeted(s)) for s in HOOKS]
    edits += [
        (s + LOAD_OFFSET, assemble(f"bg.jal {h.at:#x}", base=s))
        for h in stub.ROUTINES
        for s in h.sites
    ]
    return [*sorted(edits), (stub.STUB + LOAD_OFFSET, code)]


def sectors(off: int, n: int) -> range:
    """The file offsets of the erase sectors that bytes off..off+n touch."""
    return range(off & -SECTOR, (off + n + SECTOR - 1) & -SECTOR)


def patched(flash: bytes, data: list[tuple[int, bytes]] = ()) -> bytes:
    """`flash` (the full chip) with the hooks retargeted, the stub's sector filled and each (address, bytes) of `data` (the far
    image, the blob) in erased flash past the firmware's image. Refuses a flash that is not the firmware this patch was built
    for: every hook must hold the call we expect, the stub's sector be blank, and the whole image be FIRMWARE."""
    if len(flash) != FLASH_SIZE:
        raise ValueError(f"flash is {len(flash)} bytes, not the chip's {FLASH_SIZE}")
    sites = {**HOOKS, **{s: b for h in stub.ROUTINES for s, b in h.sites.items()}}
    for hook, expected in sorted(sites.items()):
        at = hook + LOAD_OFFSET
        if flash[at : at + len(expected)] != expected:
            raise ValueError(
                f"hook at {hook:#x} holds {flash[at : at + 4].hex()}, not {expected.hex()}: "
                "this is not the firmware the patch was built for"
            )
    code = stub.mailbox_stub()
    span = sectors(stub.STUB + LOAD_OFFSET, len(code))
    if len(span) != SECTOR:
        raise ValueError(f"the stub is {len(code)} bytes; it must fit its {SECTOR}-byte sector")
    if not (VECTORS.stop <= span.start - LOAD_OFFSET and span.stop - LOAD_OFFSET <= CODE[0]):
        raise ValueError(f"stub sector {span.start:#x} is not between the vectors and the code")
    if set(flash[span.start : span.stop]) not in ({0x00}, {0xFF}):
        raise ValueError(f"stub sectors {span.start:#x}-{span.stop:#x} are not blank")
    end = image_end(flash)
    if hashlib.sha256(flash[LOAD_OFFSET:end]).hexdigest() != FIRMWARE:
        raise ValueError("this is not the version of the firmware the patch was built for")
    out = bytearray(flash)
    for off, new in changes(code):
        out[off : off + len(new)] = new
    for addr, blob in data:  # only in erased sectors past the image
        span = sectors(addr + LOAD_OFFSET, len(blob))
        if span.start < end or span.stop > FLASH_SIZE:
            raise ValueError(f"data at {addr:#x} is not past the image's end ({end:#x})")
        if set(out[span.start : span.stop]) != {0xFF}:
            raise ValueError(f"data sectors {span.start:#x}-{span.stop:#x} are not erased")
        out[addr + LOAD_OFFSET : addr + LOAD_OFFSET + len(blob)] = blob
    return bytes(out)


def write_patched(source: Path, out: Path, data: list[tuple[int, bytes]] = ()) -> list[str]:
    """Patch the flash image at `source` into a new file `out`, never over an existing one
    (the backup included). Returns the report to print: both files' sha256 and each change."""
    flash = source.read_bytes()
    image = patched(flash, data)
    with out.open("xb") as f:
        f.write(image)
    lines = [
        f"source {source}  sha256 {hashlib.sha256(flash).hexdigest()}",
        f"wrote  {out}  sha256 {hashlib.sha256(image).hexdigest()}",
    ]
    *calls, (stub_at, ours) = changes(stub.mailbox_stub())
    for off, new in calls:
        lines.append(f"  file 0x{off:06x}: {flash[off : off + len(new)].hex()} -> {new.hex()}")
    for off, blob in [(stub_at, ours), *((addr + LOAD_OFFSET, blob) for addr, blob in data)]:
        lines.append(f"  file 0x{off:06x}: {len(blob)} bytes")
    return lines
