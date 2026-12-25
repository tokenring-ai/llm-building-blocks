// A GGUF Q8_0 matrix times activations rounded to 8 bits (mul_q8 of ../../SPEC.md) on one thread:
// AMX-INT8 tiles for batches, AVX-512 with or without VNNI for one token and for CPUs without AMX (where, for
// batches, cpu-avx512 beside this is faster).
//
// A result does not depend on the path or on the batch: the integer sum of each 32 columns is exact, and
// all paths do the same float32 operations in the same order. So an engine may give a prompt to the tiles and
// the single tokens after it to VNNI, on one machine or on several, and get the same bits.
//
// W is read as it lies in the GGUF file, at any alignment: nothing is repacked or kept between
// calls. No allocation, no global state; the caller brings the scratch memory. For several threads,
// give each its own rows: W + first * row_bytes(k), y + first, and its own scratch.
#pragma once
#include <cstddef>
#include <cstdint>

namespace q8_0_matmul_amx {

enum Path {
    BW,    // AVX-512F, BW, DQ and VL
    VNNI,  // and VNNI
    AMX    // and AMX-INT8, on Linux
};

// Whether this CPU has what the path needs. For AMX it asks Linux for the permission to use the tiles, which it
// gives to the process: call it once before the threads start.
bool available(Path path);

// The fastest path for m tokens, of those up to `most`.
Path choose(Path most, int m);

inline size_t row_bytes(int k) { return size_t(k) / 32 * 34; }  // k: a multiple of 32
size_t scratch_bytes(int k, int m);                             // for any path, 64-byte aligned

// y[t][r] = sum over j of W[r][j] x'[t][j], for m rows of x [m][k] and n rows of W, with x' the activations
// rounded as ggml does. `ldy`: floats from one token's outputs to the next, at least n. x must be finite
// and below 8.3e6 in magnitude. AMX: the tile registers are used and released.
void mul_q8(Path path, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);

}  // namespace q8_0_matmul_amx
