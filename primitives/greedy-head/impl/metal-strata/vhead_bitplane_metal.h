// vhead_bitplane_metal.h - exact 2-stage LM head for Metal: the row with the largest logit, without computing all logits.
// Both the kernels and the host include this file.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// From Strata (https://github.com/Niko1221/Strata) at 464a7bde8c67: engine/metal/kernels/vhead_bitplane.metal and its caller,
// engine/metal/src/engine/window.cpp (vhead_init, vhead_encode); impl.json says what was changed.
//
// Once for each matrix: vhead_repack (vhead_repack.cpp) fills the four buffers of the 4-bit copy. For each call, on a serial
// encoder, or with a barrier after each step, all with VheadArgs at 0:
//   vhead_prep            threadgroups (8, m) of 32 threads
//   vhead_few_<type>      threadgroups (args.n_tiles, 1) of 32, for m <= VHEAD_FEW, or
//   vhead_many_<type>     threadgroups (args.n_tiles, ceil(m / 16)) of 32
//   vhead_seed_<type>     threadgroups (m, 1) of 256
//   vhead_stage2_<type>   threadgroups (args.s2_tgs, ceil(m / 16)) of 128
//   vhead_finish          threadgroups (m, 1) of 32
// <type> is ggml's number of the format: 8 (Q8_0), 12 (Q4_K), 13 (Q5_K) or 14 (Q6_K). The binding indices are the enum below.
#pragma once
#ifndef __METAL_VERSION__
#include <cstddef>
#include <cstdint>
typedef uint32_t uint;
#endif

#define VHEAD_ROWS 32      // of a tile
#define VHEAD_GROUPS 8     // parts of the columns with a norm each
#define VHEAD_FEW 2        // tokens, the most for vhead_few

struct VheadArgs {
    uint n_in, n_out, m;
    uint n_tiles;    // ceil(n_out / 32)
    uint row_bytes;  // of the matrix
    uint s2_tgs;     // threadgroups that share the tiles in stage 2
};

enum {
    VHEAD_ARGS,
    VHEAD_W,       // the matrix, GGUF's bytes, at an even address
    VHEAD_XQ,      // char [m][n_in]
    VHEAD_XD,      // half [m][n_in / 32]
    VHEAD_ROW,     // int [m]: the result
    // The copy
    VHEAD_CODES,   // uchar [n_tiles][n_in / 32][32][16]: for each row 32 signed codes of 4 bits, the first in the low bits
    VHEAD_SCALE,   // half [n_tiles][n_in / 32][32]
    VHEAD_OFFSET,  // half [n_tiles][n_in / 32][32], for Q4_K and Q5_K
    VHEAD_RHO,     // half [n_out][8]
    // Scratch
    VHEAD_XH,      // half [m][n_in]
    VHEAD_XS,      // float2 [m][n_in / 32]
    VHEAD_XNORM,   // float [m][8]
    VHEAD_ROW_HI,  // float [n_out][m]
    VHEAD_TILE_HI, // float [n_tiles][m]
    VHEAD_TILE_LO, // float [n_tiles][m]
    VHEAD_TILE_VAL, // float [n_tiles][m]
    VHEAD_TILE_ROW, // uint [n_tiles][m]
    VHEAD_LO,      // float [m]
    VHEAD_S2_VAL,  // float [m][s2_tgs + 1]
    VHEAD_S2_ROW,  // uint [m][s2_tgs + 1]
    VHEAD_BUFFERS
};

#ifndef __METAL_VERSION__
/// Bytes of buffer `index` for these arguments; 4 for VHEAD_OFFSET if the format has no offsets.
size_t vhead_buffer_bytes(int index, int ggml_type, const VheadArgs& a);
/// Bytes of a row, or 0 if the format or width (a multiple of 256) is not supported.
uint vhead_row_bytes(int ggml_type, uint n_in);
VheadArgs vhead_args(int ggml_type, uint n_in, uint n_out, uint m);
/// Fills the copy of the matrix, on all of the processor's cores.
void vhead_repack(int ggml_type, const uint8_t* w, const VheadArgs& a, uint8_t* codes, uint16_t* scale, uint16_t* offset, uint16_t* rho);
#endif
