/* Where the shared C finds RAM and the model's blob: on the chip both are their own addresses. */
#pragma once

#define GRAM(a) ((u8 *)(a))
#define BLOB(off) ((const u8 *)(BLOB_AT + (off)))
