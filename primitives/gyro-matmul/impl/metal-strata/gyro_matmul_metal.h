// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// A matrix in one of the Gyro trellis formats times float32 activations on Metal: the arguments of the kernels in gyro_matmul.metal
// and how to dispatch them. Both the kernels and the host include this file.
//
// W is read as it lies in the GGUF file and must start on an even address. <F> is 144 (TQ2_T), 145 (TQK6), 146 (TQK7), 147 (TQP5),
// 148 (TQP6) or 149 (TQP7). Every kernel has the same bindings: 0 GyroArgs, 1 W, 2 x, 3 y [m][n], and scratch: 4 half [m][k] for
// mul_f16 and [2][m][k] for mul; 5 float [m][k / 128] for mul; 6 the splits, if any.
//
// gyro_plan gives the kernel, its tile and the number of splits that were fast on 80 GPU cores; any splits up to k / 128 are correct.
// tokens <= 4 (no scratch): gyro_rows_<mul | mul_f16>_<F>_<tokens>_<lanes>, threadgroups (ceil(n / (256 / lanes)),
// ceil(m / tokens)) of 256 threads. Otherwise:
//   mul: gyro_two_halves, threadgroups (k / 128, m) of 32 threads. mul_f16: gyro_half, dispatchThreads(k / 4, m). Then a barrier.
//   tokens == 16 or 32: gyro_direct_<mul | mul_f16>_<F>_<tokens / 16>, threadgroups (ceil(n / 128), ceil(m / tokens), splits) of 128
//   threads. tokens == 128: gyro_shared_<mul | mul_f16>_<F>, threadgroups (ceil(n / 32), ceil(m / 128), splits) of 128 threads.
//   Each split takes a share of the columns. With one split the result is y. With more, bind scratch 6, float [splits][m][n], in
//   place of y; then a barrier and gyro_add, dispatchThreads(m * n).
// The weights: gyro_decode_<F>, y as [n][k], dispatchThreads(n * (k / 32)) in threadgroups of 256.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct GyroArgs {
    uint m, n, k;
    uint splits;
};

#ifndef __METAL_VERSION__
inline uint gyro_block_bytes(uint type) {
    return type == 144 ? 34 : type == 145 ? 26 : type == 146 ? 30 : type == 147 ? 42 : type == 148 ? 50 : type == 149 ? 58 : 0;
}
struct GyroPlan {
    uint tokens, lanes, splits;  // lanes that share a row in gyro_rows
};
inline GyroPlan gyro_plan(uint m, uint n, uint k) {
    const double weights = double(n) * k;
    if (m <= 4 || (m <= 16 && weights * m <= 35e6)) return {m == 1 ? 1u : m == 2 ? 2u : 4u, m == 1 || n < 2048 ? 16u : 8u, 1};
    const uint tokens = m > (weights <= 4e6 ? 32 : 64) ? 128 : m > 16 ? 32 : 16;
    // A GPU core needs several simdgroups to be busy, and many short ones end more evenly than a few long ones.
    const uint at_once = tokens == 16 ? 16 : 32, tiles = (n + 31) / 32 * ((m + at_once - 1) / at_once), blocks = k / 128;
    uint splits = 1;
    while (splits < 16 && splits * 2 <= blocks && (tiles * splits < 640 || (splits < 4 && tiles <= 1024 && blocks >= 16))) splits *= 2;
    return {tokens, 0, splits};
}
#endif
