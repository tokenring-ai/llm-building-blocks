// Block attention residuals on Metal: the arguments of the kernels in attention_residuals.metal and how to dispatch them.
// Both the kernels and the host include this file.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define AR_SUM 128  // columns after which a new sum begins: one sum over thousands is not accurate enough

struct ArArgs {
    uint m, h, slots;
    float scale, eps;
    uint src[16];
    uint rank;
    uint piece, pieces;  // of the product with `down`: columns, a multiple of AR_SUM, and how many make 2 h
};
