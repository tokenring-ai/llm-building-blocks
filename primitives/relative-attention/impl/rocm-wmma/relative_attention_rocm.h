// Attention with relative positions, a sink and a gate on ROCm. Formulas and shapes: ../../SPEC.md. All pointers are device
// memory; those of attend are aligned to 16 bytes. Calls launch on `stream` and do not wait. They return 0, or 1 with the
// reason in relative_attention_rocm_error() (of the calling thread).
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

enum { RELATIVE_ATTENTION_F32 = 0, RELATIVE_ATTENTION_F16 = 1, RELATIVE_ATTENTION_Q8_0 = 8, RELATIVE_ATTENTION_BF16 = 30 };  // ggml's numbers

struct RelativeAttentionCache {
    int type;
    void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0
    uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};

struct RelativeAttentionShape {
    int m, n;             // tokens; positions so far, theirs included
    int cap;              // rows of the cache: position p is in row p % cap
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: at most 256; for attend a multiple of 8; with Q8_0 a multiple of 32
    int rel;              // of a relative input: at most 32
};

struct RelativeAttentionScores {
    int window, extent;  // positions a token sees, its own included, 0: all; columns of the table
    float scale;         // the logits: up to a million
    const float *r, *table, *sink, *gate;
};

// Bytes of device memory that attend needs for intermediate results, aligned to 16.
size_t relative_attention_rocm_scratch_bytes(const RelativeAttentionShape& s, const RelativeAttentionScores& a, const RelativeAttentionCache& k,
                                             const RelativeAttentionCache& v);
// Two calls that may overlap need two scratch buffers.
int relative_attention_rocm(const RelativeAttentionShape& s, const RelativeAttentionScores& a, const float* q, const RelativeAttentionCache& k,
                            const RelativeAttentionCache& v, float* y, void* scratch, hipStream_t stream);

struct RelativeAttentionInputs {
    const float *q, *r, *gate, *k_new, *v_new, *q_scale, *r_scale;
    float qk_max, rel_max, norm_eps, log_floor, log_alpha;
};
// q, r and gate may be those of the inputs.
int relative_attention_rocm_prepare(const RelativeAttentionShape& s, const RelativeAttentionInputs& in, float* q, float* r, float* gate,
                                    const RelativeAttentionCache& k, const RelativeAttentionCache& v, hipStream_t stream);
const char* relative_attention_rocm_error();
