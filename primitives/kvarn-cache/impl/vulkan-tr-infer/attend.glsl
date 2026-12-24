// What the two walks over the cache share: attend_plain.comp and attend_codes.comp. See there.
//
// Copyright 2026 Mark Dierolf
// SPDX-License-Identifier: MIT
//
// From kv-attention's vulkan-cooperative (attend.comp and cache.glsl) in this repository.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 16);  // DenormPreserve

layout(constant_id = 1) const uint WIDE = 2;       // DIM / 64, rounded up to 1, 2 or 4
layout(constant_id = 2) const uint SUBGROUPS = 8;  // a multiple of WIDE
layout(constant_id = 3) const uint STEP = 32;      // 16 or 32
layout(local_size_x_id = 4) in;                    // 32 * SUBGROUPS
#include "kvarn.glsl"

layout(push_constant) uniform Push {
    uint m, n;
    uint group;     // query heads that share a head of the cache
    uint kv_heads;
    uint window;    // 0: no limit
    uint ring;
    uint stride;    // words from one record to the next
    uint first;     // the first position of this part of the cache that is walked over, a multiple of 128 for records
    uint piece;     // positions in a piece, a multiple of STEP, for records of 128
    uint base;      // the number of its first piece among all of them
    uint own;       // attend_plain: 1 for the tiles that the queries are in, 0 for tile 0
    float scale;    // times log2(e): the logits count in powers of two
} p;
layout(set = 0, binding = 3) writeonly buffer Part { float part_[]; };  // [pieces][m][heads][DIM]
layout(set = 0, binding = 4) writeonly buffer Heads { vec2 heads[]; };  // [pieces][m][heads]: exponent, sum of the weights

const float NOTHING = -1e30;  // the exponent of a sum that has seen nothing yet
const float HIDDEN = -3e30;   // the logit of a position that a query does not see

const uint WIDTH = 64 * WIDE, GROUPS = SUBGROUPS / WIDE, HALF = STEP / 2, OWN = HALF / WIDE;
// Rows are longer than their contents: shared memory has banks, and rows at multiples of 128 bytes would meet in them.
const uint LOGIT_ROW = STEP + 4, WEIGHT_ROW = STEP / 2 + 4;

#define MATRIX(T, USE) coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUse##USE>
const uint ELEMENTS = 8;  // of a matrix, that an invocation of 32 holds

// Plain accesses of shared memory. GLSL makes each one available to or visible in the whole workgroup by itself, for which
// AMD's compiler waits after every instruction; here `meet` does it once for all.
spirv_instruction(id = 62) void put(spirv_by_reference uint to, uint x, spirv_literal int operands);
spirv_instruction(id = 62) void put(spirv_by_reference float to, float x, spirv_literal int operands);
spirv_instruction(id = 61) float get(spirv_by_reference float from, spirv_literal int operands);
const int SHARED = 0x20;  // NonPrivatePointer
void meet() {
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeWorkgroup, gl_StorageSemanticsShared,
                   gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible);
}

// Queries are numbered within a head of the cache: the heads of the first token that use it, those of the next ...
uint queries() { return p.m * p.group; }
uint position_of(uint r) { return p.n - p.m + r / p.group; }
uint first_of(uint r) {
    const uint at = position_of(r);
    return p.window != 0 && at >= p.window ? at - p.window + 1 : 0;
}
uint output_of(uint kv, uint r) { return r / p.group * (p.group * p.kv_heads) + kv * p.group + r % p.group; }

// The power of two that brings a peak into [2^14, 2^15), as an exponent, within what a float32 can be.
int lift(uint peak) { return clamp(14 - (int(peak >> 23 & 255) - 127), -126, 126); }
// x at 11 significant bits, which a float16 holds. By hand: compilers take float(float16_t(x)) for x and lose the rest.
vec2 upper(vec2 x) { return uintBitsToFloat((floatBitsToUint(x) + 0x1000u) & 0xffffe000u); }
vec4 upper(vec4 x) { return uintBitsToFloat((floatBitsToUint(x) + 0x1000u) & 0xffffe000u); }
float times(int e) { return uintBitsToFloat(uint(e + 127) << 23); }
float power(float e) { return uintBitsToFloat(uint(int(max(e, -127.0)) + 127) << 23); }  // 2^e for e <= 127, 0 below 2^-126
