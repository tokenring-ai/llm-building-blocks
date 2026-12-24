// A matrix in one of GGUF's IQ formats times float32 activations on Metal: the arguments of the kernels in
// iq_matmul.metal and how to dispatch them. Both the kernels and the host include this file.
//
// W is read as it lies in the GGUF file and must start on an even address. <F> is ggml's number of the format: 16
// (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 21 (IQ3_S), 22 (IQ2_S) or 23 (IQ4_XS). Every kernel has the same bindings:
//   0 IqArgs, 1 W, 2 x, 3 y [m][n], and scratch for mul_q8: 4 float [m][k], 5 float [m][k / 256];
// 6 the splits, if any.
//
// Up to IQ_FEW tokens:
//   mul_q8 only: iq_round, dispatchThreads(k / 8, m) in threadgroups of (128, 1); a barrier; and scratch 4 in
//   place of x below.
//   iq_rows_<F>, threadgroups (ceil(n / (4 * IQ_ROWS)), m) of 128 threads.
// More tokens:
//   mul_q8 only: iq_codes, dispatched like iq_round; a barrier;
//   iq_tile_<mul | mul_q8>_<F>_<T>_<S>, threadgroups (ceil(n / 32), ceil(m / (T * S)), splits) of S * 32 threads,
//   where T is 16 for up to 16 tokens and 32 for more, and S is 4 from IQ_SHARED tokens on and 1 below. Each split
//   takes a share of the columns. With one split the result is y. With more, bind scratch 6, float
//   [splits][m][n], in place of y; then a barrier and iq_add, dispatchThreads(m * n). iq_splits gives a good number:
//   a simdgroup waits most of the time, and a GPU core needs about 8 of them to be busy.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

#define IQ_FEW 2
#define IQ_SHARED 65
#define IQ_ROWS 2      // of a simdgroup of iq_rows
#define IQ_FLIGHT 640  // simdgroups wanted at a time, for 80 GPU cores

struct IqArgs {
    uint m, n, k;
    uint splits;
};

#ifndef __METAL_VERSION__
inline uint iq_block_bytes(uint type) {
    return type == 16 ? 66 : type == 17 ? 74 : type == 22 ? 82 : type == 18 ? 98 : type == 21 ? 110 : type == 23 ? 136 : 0;
}
inline uint iq_splits(uint m, uint n, uint k, uint tokens) {
    const uint tiles = (n + 31) / 32 * ((m + tokens - 1) / tokens), blocks = k / 256;
    uint splits = 1;
    while (splits < 16 && splits * 2 <= blocks && tiles * splits < IQ_FLIGHT) splits *= 2;
    return splits;
}
#endif
