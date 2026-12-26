// SPDX-License-Identifier: MIT
// What binding.mm hands to the kernels of sk_metal.metal.
#pragma once

// Which entries (rows of x) meet which matrix: all the only one; those of a token its experts, one by one; or the same grouped by expert.
enum { SK_ONE, SK_SINGLE, SK_GROUPED };
// Forms of prepared activations: float32; rounded to 8 bits but in float32; upper and lower parts in float16; codes in float16.
enum { SK_FLOAT, SK_ROUNDED, SK_SPLIT, SK_CODES };

struct SkArgs {
    int rows, k;      // of the matrices of a product
    int side;         // 0: gate and up, 1: down
    int entries;      // rows of x: tokens, or places of tokens at experts
    int tile;         // entries of a tile
    int pitch;        // rows from the upper to the lower parts
    int n, top;       // experts, and how many a token has
    int up_groups, down_groups;  // threadgroups across the outputs of the two products
};
