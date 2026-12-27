/* The hash every draw and every shape of the land comes from (tiles.garden.hash3): lowbias32 of three words. */
#pragma once
#include "chip.h"

static u32 hash3(u32 a, u32 b, u32 c) {
    u32 x = a * 0x9E3779B1u + b * 0x85EBCA77u + c * 0xC2B2AE3Du;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}
