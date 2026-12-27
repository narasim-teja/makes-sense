/* The scaler bank, whose sub-banks a select byte picks. The firmware's interrupts write that byte too: they are held off here, and
   it is put back. */
#include "cpu.h"
#include "mt9700.h"

u32 scaler_frame_edge(void) {
    u32 sr = interrupts_off();
    u32 select = REG8(SCALER_SELECT);
    REG8(SCALER_SELECT) = FRAME_EDGE_SUB;
    u32 v = REG8(RIU(SCALER_BANK + FRAME_EDGE_REG)) & FRAME_EDGE_BIT;
    REG8(SCALER_SELECT) = (u8)select;
    spr_write(SPR_SR, sr);
    return v;
}
