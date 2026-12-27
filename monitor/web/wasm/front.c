/* The layers before the land, each painted alone by the chip's own functions. */
#include "../../tiles/c/worlds_front.c"
#include "web.h"

void web_front(const struct landscape_view *v, struct world_cell *at, u32 layer) {
    cell_open(at);
    if (layer == WEB_FALLING) {
        if (v->density) falling(v);
    } else if (layer == WEB_GRASS) {
        if (cell->y0 + SV(CH) > H - SV(NEAR_ROWS)) near_grass(v);
    } else if (layer == WEB_TREES) frame_trees(v), sprites_in(v, LANDSCAPE_LANE_AIR);
    else if (layer == WEB_BIRDS) sprites_in(v, LANDSCAPE_LANE_BIRDS);
    else {
        struct plants_here here;
        plants_of_cell(v, &here);
        lane_in(v, &here, (s32)layer - WEB_LANE0);
    }
}
