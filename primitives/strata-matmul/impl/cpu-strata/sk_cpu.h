// SPDX-License-Identifier: MIT
// Products with weights in Strata's S_K formats, and the experts that use them, for one thread of an x86-64 CPU.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata_sk {

bool available();      // AVX-512 F, BW, DQ, VL, VNNI and VBMI
bool amx_available();  // AMX-INT8; asks Linux for the permission to use it
int block_bytes(int code);  // of 256 weights; 0: no such format

// Bytes of scratch memory, aligned to 64, for m tokens of k columns.
size_t scratch_bytes(int k, int m);

// y[t][r] = row r of W times x[t], for n rows of k columns, k a multiple of 128. y has ldy floats a token.
void mul(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch);
// The same with x rounded to 8 bits by 64 columns.
void mul_a8(int code, const uint8_t* W, int n, int k, const float* x, int m, float* y, size_t ldy, void* scratch, bool amx);

struct Expert {
    const uint8_t *gate_up, *down;  // [2 ffn][h] and [h][ffn]
    int gate_up_code, down_code;
    const uint16_t* s;  // [ffn] float16, or null
};
size_t experts_scratch_bytes(int m, int n, int k, int h, int ffn);
// y[t] = sum over the k experts e of token t: weight * down_e R(silu(gate_e R(x)) * (up_e R(x)) / s_e). a8: with rounded activations.
void experts(const Expert* e, int n, const int32_t* idx, const float* weight, int k, const float* x, int m, int h, int ffn, float* y,
             void* scratch, bool a8, bool amx);

}  // namespace strata_sk
