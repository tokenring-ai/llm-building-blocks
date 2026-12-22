// A GGUF block-quantized matrix times float32 activations on Metal: the arguments of the kernels in
// quantized_matmul.metal and how to dispatch them. Both the kernels and the host include this file.
//
// W is read as it lies in the GGUF file, not repacked, and must start on a 4-byte boundary. <F> is ggml's
// number of the format, 8 (Q8_0) or 12 (Q4_K). Every kernel has the same bindings:
//   0 QmmArgs, 1 W, 2 x, 3 y [m][n], and scratch: 4 int8 [m][k], 5 float [m][k / 32], 6 float [m][k / 32],
// 7 the splits, if any.
//
// Up to QMM_FEW tokens:
//   mul_q8 only: qmm_round_<F>, dispatchThreads(32 * k / columns of a block, m) in threadgroups of
//   (128, 1), with scratch 4 as float [m][k]; a barrier; and that scratch in place of x below.
//   qmm_rows_<F>, threadgroups (ceil(n / QMM_ROWS), m) of 128 threads.
// More tokens:
//   mul_q8: qmm_digits_<F>, mul with Q4_K: qmm_sums, both dispatched like qmm_round; a barrier;
//   qmm_tile_<mul | mul_q8>_<F>_<T>, threadgroups (ceil(n / 32), ceil(m / T), splits) of 32 threads, where
//   T is 16 for up to 16 tokens and 32 for more. Each split takes a share of the columns. With one split
//   the result is y. With more, bind scratch 7, float [splits][m][n], in place of y; then a barrier and
//   qmm_add, dispatchThreads(m * n). qmm_splits gives a good number: a simdgroup waits most of the time,
//   and a GPU core needs about 8 of them to be busy.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define QMM_FEW 2
#define QMM_ROWS 2
#define QMM_FLIGHT 640  // simdgroups wanted at a time, for 80 GPU cores

struct QmmArgs {
    uint m, n, k;
    uint splits;
};

#ifndef __METAL_VERSION__
inline uint qmm_splits(uint m, uint n, uint k, uint tokens) {
    const uint tiles = (n + 31) / 32 * ((m + tokens - 1) / tokens), blocks = (k + 255) / 256;
    uint splits = 1;
    while (splits < 16 && splits * 2 <= blocks && tiles * splits < QMM_FLIGHT) splits *= 2;
    return splits;
}
#endif
