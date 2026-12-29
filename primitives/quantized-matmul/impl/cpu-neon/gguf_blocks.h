// Single numbers from the bytes of GGUF's blocks, in plain code. Not for IQ1, IQ2 and IQ3. The layouts are ggml's (MIT, see LICENSE).
#pragma once
#include <cstdint>

#include "gguf_matmul.h"

namespace gguf_neon {

// Code, scale and minimum of column c of a block, from the bytes of the file; `scale` and `minimum` are of c's 16 or 32 columns.
template <Type T>
inline int code(const uint8_t* w, int c) {
    const int j = c % 32, a = c / 128, p = c / 32 % 4;
    if (T == Q8_0) return w[2 + c];
    if (T == Q4_K || T == Q5_K) {
        const int byte = w[(T == Q4_K ? 16 : 48) + 32 * (c / 64) + j], q = c / 32 % 2 ? byte >> 4 : byte & 15;
        return T == Q5_K ? q | (w[16 + j] >> c / 32 & 1) << 4 : q;
    }
    if (T == Q6_K) return (w[64 * a + 32 * (p % 2) + j] >> 4 * (p / 2) & 15) | (w[128 + 32 * a + j] >> 2 * p & 3) << 4;
    if (T == Q3_K) return (w[32 + 32 * a + j] >> 2 * p & 3) | (w[j] >> (4 * a + p) & 1) << 2;
    if (T == Q2_K) return w[16 + 32 * a + j] >> 2 * p & 3;
    if (T == IQ4_XS) w += 8 + 16 * (c / 32), c = j;
    else w += block_bytes(T) - 16;
    const int q = c < 16 ? w[c] & 15 : w[c - 16] >> 4;
    return T == Q5_0 || T == Q5_1 ? q | (w[c / 8 - 4] >> c % 8 & 1) << 4 : q;
}
template <Type T>
inline int scale(const uint8_t* w, int u) {
    if (T == Q4_K || T == Q5_K) return u < 4 ? w[4 + u] & 63 : (w[8 + u] & 15) | (w[u] >> 6) << 4;
    if (T == Q6_K) return int8_t(w[192 + u]);
    if (T == Q3_K) return ((u < 8 ? w[96 + u] & 15 : w[88 + u] >> 4) | (w[104 + u % 4] >> 2 * (u / 4) & 3) << 4) - 32;
    if (T == Q2_K) return w[u] & 15;
    return ((w[4 + u / 2] >> 4 * (u % 2) & 15) | (w[2 + u / 4] >> 2 * (u % 4) & 3) << 4) - 32;  // IQ4_XS
}
template <Type T>
inline int minimum(const uint8_t* w, int u) {
    if (T == Q2_K) return w[u] >> 4;
    return u < 4 ? w[8 + u] & 63 : (w[8 + u] >> 4) | (w[4 + u] >> 6) << 4;
}

}  // namespace gguf_neon
