/* The background's layers, each painted alone by the chip's own functions. */
#include "../../tiles/c/worlds_back.c"
#include "web.h"

void web_back(const struct landscape_view *v, struct world_cell *at, u32 layer) {
    const s32 xa = at->x0, xb = xa + SV(CW) - 1;
    win = xa - WS(RIPPLES), made = 0;
    scenery_window(v);
    for (s32 y = at->y0; y < at->y0 + SV(CH); y++) {
        u8 *out = &at->ink[SV(CW) * (y - at->y0)];
        for (s32 i = 0; i < SV(CW); i++) out[i] = NONE;
        if (layer == WEB_LAND) ground_row(v, y, xa, xb, out);
        else if (layer == WEB_LAKE) {
            if (y >= SV(WATER)) lake_row(v, y, xa, xb, out);
        } else if (layer == WEB_SKY) aurora_row(v, y, xa, xb, out, SV(CW)), heavens_row(v, y, xa, xb, out);
        else if (layer == WEB_CLOUDS) clouds_row(v, y, xa, xb, out, SV(CW));
        else if (y < SV(WATER)) {
            if (layer == WEB_FAR_LAND) far_land_row(v, y, xa, xb, out, SV(CW), 0);
            else if (y < SV(WATER) - ART(SHORE)) near_land_row(y, xa, xb, out, SV(CW));
            else
                for (s32 i = 0; i < SV(CW); i++) out[i] = I(GRASS_FAR);
        }
    }
}
