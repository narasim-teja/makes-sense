"""The bootloader: flash 0-0x6000, the program that runs first and starts the image.

Measured on the dump (tests/test_boot.py). It is an AEON program of its own,
mapped at address 0 as the image is once running: vectors every 0x100 from 0x100, main code 0x1000-0x252F, and a section at
0x2530-0x272B that runs from on-chip memory (IMI, 0x90000000). Then come
printf's jump table and the strings. Reset clears 0xB0000008-0xB00001F0,
sets r1 = 0xB000BFFC and jumps to main (0x1101).

Main sets up clocks and IO through the RIU, and prints (printf, 0x1CD9) the
IO bases. Then:
- it copies 512 bytes from 0x2530 (`SysInit_ResetSPIBase`) to IMI;
- it adds 0x6000 to the global `SPI_BASE`, which reset cleared, so the base
  is 0x6000;
- it masks interrupts and runs the copy.

The copy switches the instruction cache off and writes the base, in 16-bit
halves, to the flash-mapping registers (`SPI_BASE_REGS`). It reads them back
until they agree, then jumps to 0x100, the image's reset vector now that
address 0 is flash 0x6000.

So the image is not checked. The base never depends on flash contents, and
no address the bootloader builds points into the flash past itself. Neither
the header words at 0x6010 nor the trailer after the image's data are read.
They are presumably for HP's update tool (Verify). The firmware does not
check itself either: it builds no CRC constant, and its only 0x55AA test is
of its settings.
"""

from .image import LOAD_OFFSET, Image

CODE = ((0x1000, 0x252F), (0x2530, 0x272B))  # main code; the section run from IMI
MAIN = 0x1101
SWITCH = 0x2530  # SysInit_ResetSPIBase, copied to IMI and run there
IMI = 0x90000000
SPI_BASE = 0xB0000054  # global: the flash offset the image is mapped from
SPI_BASE_REGS = (
    0x2D38,
    0x2D3A,
    0x2D3C,
    0x2D3E,
)  # registers (bank 0x2D): two copies, low and high half


def bootloader(dump: bytes) -> Image:
    """The bootloader's address space: flash up to where the image starts."""
    return Image(dump, offset=0, code=CODE, end=LOAD_OFFSET)
