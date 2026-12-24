// The record of the variance-normalised cache (KVarN, kvarn_k4v2_g128) and what the shaders here share. ../../SPEC.md has the
// byte layout.
//
// Copyright 2026 Huawei Technologies Switzerland AG
// Copyright contributors to the vLLM project
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: Apache-2.0
//
// MODIFIED FILE. The record layout derives from KVarN (https://github.com/huawei-csl/KVarN at 7586257f, Apache-2.0), by way of
// tr-infer's CUDA kernels and this primitive's cuda-tr-infer; rewritten in GLSL.
layout(constant_id = 0) const uint DIM = 128;  // channels of a head: 32, 64, 128, 256 or 512
const uint T = 128;                            // positions of a tile
const uint R = DIM / 32;                       // channels of an invocation, when a subgroup has a row: lane + 32 j

// Where the parts of a record start, in words of 4 bytes
const uint K_CODES = 0, K_STEP = 16 * DIM, K_LOW = K_STEP + DIM / 2, K_TOKEN = 17 * DIM, V_CODES = K_TOKEN + T / 2;
const uint V_CHANNEL = V_CODES + 8 * DIM, V_STEP = V_CHANNEL + DIM / 2, V_LOW = V_STEP + T / 2, USED = V_LOW + T / 2;

// Float16 by hand: the built-in conversions may take subnormal numbers for zero, and need not round to nearest.
float from_half(uint h) {  // mix() is a selection; ?: may become a branch
    const uint a = h & 0x7fffu;
    const float v = mix(uintBitsToFloat((a << 13) + 0x38000000u), float(a) / 16777216.0, a < 0x400u);
    return uintBitsToFloat(floatBitsToUint(v) | (h & 0x8000u) << 16);
}
uint to_half(float x) {  // halves to even
    const float a = abs(x);
    const uint u = floatBitsToUint(a);
    const uint h = a < 1.0 / 16384.0 ? uint(roundEven(a * 16777216.0)) : u + 0xfffu + (u >> 13 & 1u) - 0x38000000u >> 13;
    return h | floatBitsToUint(x) >> 16 & 0x8000u;
}

// The Hadamard transform, not normalised, of a row that a subgroup of 32 has in registers.
void butterflies(inout float v[R]) {
    const uint lane = gl_SubgroupInvocationID;
#define BETWEEN_LANES(H)                                       \
    [[unroll]] for (uint j = 0; j < R; ++j) {                  \
        const float other = subgroupShuffleXor(v[j], H);       \
        v[j] = (lane & H) != 0 ? other - v[j] : v[j] + other;  \
    }
    BETWEEN_LANES(1)
    BETWEEN_LANES(2)
    BETWEEN_LANES(4)
    BETWEEN_LANES(8)
    BETWEEN_LANES(16)
    [[unroll]] for (uint h = 1; h < 16; h *= 2)
        [[unroll]] for (uint j = 0; j < R; ++j)
            if (h < R && (j & h) == 0) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}
