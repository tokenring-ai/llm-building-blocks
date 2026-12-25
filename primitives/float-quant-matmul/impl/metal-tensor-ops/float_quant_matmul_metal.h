// A matrix of NVFP4, FP8, MXFP4 or MXFP8 numbers times float32 activations on Metal: the arguments of the kernels in
// float_quant_matmul.metal and how to dispatch them. Both the kernels and the host include this file. Formulas and
// tensors: ../../SPEC.md.
//
// The matrix is read as the checkpoint holds it; it starts on a 4-byte boundary. The function constants are 0 int `format`
// (0 to 5), 1 bool whether k is a multiple of 16, 2 bool whether it is mul_mxfp8, 3 int m for fqm_rows_mx. Every kernel has the same bindings:
//   0 FqmArgs, 1 W, 2 scale (uint8 for NVFP4 and the MX formats, else float), 3 x, 4 y [m][n]; scratch:
//   for mul_quant 5 float [m][k], 6 float [m][ceil(k / 128)]; for mul_mxfp8 5 half [m][k], 6 short [m][k / 32];
//   7 the splits, if any.
//
// mul_quant first rounds the activations, with a barrier after each:
//   format 2 only: fqm_peak, threadgroups (m) of 1024 threads
//   fqm_round (up to FQM_FEW tokens) or fqm_codes, threadgroups (ceil(k / 128), m) of 32 threads
// mul_mxfp8 does so with fqm_codes_mx for any number of tokens, threadgroups as above.
// Up to FQM_FEW tokens:
//   fqm_rows, threadgroups (ceil(n / FQM_ROWS), m) of 32 threads, for mul_quant with scratch 5 in place of x.
//   MX formats, up to FQM_FEW_MX: fqm_rows_mx, threadgroups (ceil(n / FQM_ROWS), 1).
// More tokens:
//   fqm_tile_<mul | mul_quant>_<T>, for the MX formats fqm_tile_mx_<mul | mul_mxfp8>_<T>, threadgroups
//   (ceil(n / 32), ceil(m / T), splits) of 32 threads, where T is 16 for up to 16 tokens and 32 for more. Each split
//   takes a share of the columns. With one split the result is y. With more, bind scratch 7, float [splits][m][n], in
//   place of y; then a barrier and fqm_add, for mul_mxfp8 fqm_add_mx, dispatchThreads(m * n).
//   Activations of mul stay below 2^110 (1e33): codes and activations are summed before the scales come in.
//   fqm_splits gives a good number: a simdgroup waits most of the time, and a GPU core needs about 8 to be busy.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define FQM_FEW 2
#define FQM_FEW_MX(rounded) ((rounded) ? 6 : 8)  // of the MX formats, rounded for mul_mxfp8
#define FQM_ROWS 2
#define FQM_FLIGHT 640  // simdgroups wanted at a time, for 80 GPU cores

struct FqmArgs {
    uint m, n, k;
    uint splits;
    float global_scale, x_scale;  // 1 where a format has none
};

#ifndef __METAL_VERSION__
inline uint fqm_splits(uint m, uint n, uint k, uint tokens) {
    const uint tiles = (n + 31) / 32 * ((m + tokens - 1) / tokens), pieces = (k + 127) / 128;
    uint splits = 1;
    while (splits < 16 && splits * 2 <= pieces && tiles * splits < FQM_FLIGHT) splits *= 2;
    return splits;
}
#endif
