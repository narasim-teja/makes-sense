"""What the C that draws in the OSD (scalers/mt9700/c) reads of the chip, for a display's chip.h."""

from pathlib import Path

from . import osd, riu, scaler

SOURCE = Path(__file__).resolve().parents[1] / "c"


def defines() -> dict[str, int]:
    """A bus address where the C reads it as it is, a register's number where it goes through RIU."""
    sub, offset, bit = scaler.FRAME_EDGE
    return {
        "RIU_BASE": riu.RIU_BASE,
        "SCALER_SELECT": riu.bus_address(scaler.SCALER_SELECT),
        "SCALER_BANK": scaler.SCALER_SELECT,
        "FRAME_EDGE_SUB": sub,
        "FRAME_EDGE_REG": offset,
        "FRAME_EDGE_BIT": bit,
        "OSD_DATA_REG": osd.PORT_DATA,
        "OSD_CODE_HIGH_REG": osd.CODE_HIGH,
        "OSD_SELECT_REG": osd.PORT_SELECT,
        "OSD_FONT_MODE_REG": osd.FONT_MODE,
        "OSD_DEPTH_REG": osd.FIRST_2BPP_CODE,
        "OSD_PORT_MASK": osd.PORT_MASK,
        "OSD_PORT_PALETTE_INDEX": osd.PORT_PALETTE_INDEX,
        "OSD_PORT_PALETTE": osd.PORT_PALETTE_B,
        "PORT_ADDRESS": osd.PORT_ADDRESS,
        "PORT_CODE": osd.PORT_CODE,
        "PORT_ATTR": osd.PORT_ATTR,
        "PORT_FONT": osd.PORT_FONT,
        "WINDOW_REGS": osd.WINDOW_BASE,
        "WINDOW_STRIDE": osd.WINDOW_STRIDE,
        "OSD_ATTRIBUTE_STEP": osd.attribute(1),
        "FONT_FIRST": osd.font_address(0),
        "FONT_STEP": osd.SLOT_CELLS,
    }


def c_source() -> list[str]:
    return [
        "#define RIU(reg) (RIU_BASE + 2u * (reg) - ((reg) & 1u))",
        "#define WINDOW_REG(w, off) (WINDOW_REGS + WINDOW_STRIDE * (w) + (off))",
    ]
