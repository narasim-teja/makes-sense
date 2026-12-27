"""The M27f firmware image: how flash bytes map to the addresses the code uses.

Measured on a dump of an M27f's 1 MB SPI flash (tests/test_image.py):

- Address = file offset - 0x6000 (`LOAD_OFFSET`). Three independent signals
  agree, each checked against every 4 KB offset from 0 to 0xC000.
  - Constants the code builds land on string starts: 196 distinct, against
    at most 11 under any other offset.
  - Little-endian data words point at 72 distinct function entries,
    against at most 14 for any other offset or byte order.
  - Address 0x100 holds the OpenRISC reset sequence (`bn.ori r3, r0, 0x1;
    bg.mtspr r0, r3, 0x11`).
  - The bootloader sets the flash mapping to exactly this offset
    (`hp_m27f.boot`).
- Data is little-endian (the function-pointer words above).
- Code: OpenRISC-style exception vectors every 0x100 from 0x100 (reset), zero
  fill, then the main code 0x4000-0x4E421. Each vector saves the registers
  in a 284-byte frame and jumps to its handler, with r9 set to a shared
  return stub. Every branch target in that range lands on an
  instruction start, and its last function returns at 0x4E41F. Data follows.
- The image ends at the file offset its header word at file 0x6020 holds
  (0xA2FC0), plus an 8-byte trailer; the flash is erased from there to the
  next sector (`image_end`). Neither the bootloader nor the image reads
  these words (`hp_m27f.boot`).
- 0xB0000000 is RAM for globals: menu state, the OSD cursor, the RIU base
  pointer.

The dump is HP's firmware, so it is not in the repository. Put your own at
`firmware.bin` beside this package (read it with `probes/mstar-isp`).
"""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

from aeon import decode_region
from aeon.encoding import Flow
from aeon.program import Program

LOAD_OFFSET = 0x6000  # file offset of address 0
CODE = (0x4000, 0x4E421)  # main code region, addresses
RESET = 0x100
VECTORS = range(RESET, 0x1000, 0x100)
DATA_ORDER = "little"
END_WORD = LOAD_OFFSET + 0x20  # file offset of the header word: the image's end
TRAILER = 8  # bytes after that end before the flash is erased

DUMP = Path(__file__).resolve().parents[1] / "firmware.bin"


def image_end(dump: bytes) -> int:
    """File offset just past the image: the header's end word plus the trailer."""
    return int.from_bytes(dump[END_WORD : END_WORD + 4], DATA_ORDER) + TRAILER


class Image:
    """One program's address space in the flash: code and little-endian data.
    By default the main firmware; `hp_m27f.boot` makes the bootloader's."""

    def __init__(
        self,
        dump: bytes,
        offset: int = LOAD_OFFSET,
        code: Sequence[tuple[int, int]] = (CODE,),
        end: int | None = None,
    ):
        """`dump[offset:end]` is mapped at address 0; `code` holds its code
        regions besides the vectors (addresses)."""
        self.bytes = dump[offset:end]
        self.code = tuple(code)

    @classmethod
    def load(cls, path: Path = DUMP) -> "Image":
        return cls(path.read_bytes())

    @cached_property
    def vectors(self) -> dict[int, tuple[int, int]]:
        """Vector address -> its code region: up to and including the jump that
        leaves the vector (or a return). Vectors with no code are left out."""
        out = {}
        for v in VECTORS:
            if not any(self.bytes[v : v + 3]):
                continue
            for ins in decode_region(self.bytes, v, nbytes=0x100):
                leaves = ins.flow is Flow.JUMP and not v <= ins.targets[0] < v + 0x100
                if leaves or ins.flow is Flow.RETURN:
                    out[v] = (v, ins.addr + ins.length)
                    break
        return out

    @cached_property
    def handlers(self) -> frozenset[int]:
        """Where the vectors jump to when they leave: the handlers' entries."""
        out = set()
        for start, end in self.vectors.values():
            *_, last = decode_region(self.bytes, start, nbytes=end - start)
            out.update(last.targets)
        return frozenset(out)

    @cached_property
    def program(self) -> Program:
        return Program(
            self.bytes,
            [*self.vectors.values(), *self.code],
            data_order=DATA_ORDER,
            entries=frozenset(self.vectors) | self.handlers,
        )

    def read(self, addr: int, n: int) -> bytes:
        if not 0 <= addr <= len(self.bytes) - n:
            raise IndexError(f"0x{addr:X}+{n} is outside the image")
        return self.bytes[addr : addr + n]

    def u16(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 2), "little")

    def cstring(self, addr: int) -> bytes:
        return self.bytes[addr : self.bytes.index(b"\0", addr)]
