/* What the page's pieces of C share: the picture's layers, from the back, and who paints one of them alone. */
#pragma once
#include "worlds.h"

extern u32 web_ms; /* the program's time: when the last step was done */

enum web_layer { WEB_SKY, WEB_CLOUDS, WEB_FAR_LAND, WEB_NEAR_LAND, WEB_LAKE, WEB_LAND, WEB_BIRDS, WEB_LANE0, WEB_LANE1, WEB_LANE2, WEB_TREES, WEB_GRASS, WEB_FALLING, WEB_LAYERS };

/* One cell of a layer with nothing before it, NONE where the layer leaves it open. */
void web_back(const struct landscape_view *v, struct world_cell *at, u32 layer);  /* WEB_SKY .. WEB_LAND */
void web_front(const struct landscape_view *v, struct world_cell *at, u32 layer); /* WEB_BIRDS .. WEB_FALLING */
