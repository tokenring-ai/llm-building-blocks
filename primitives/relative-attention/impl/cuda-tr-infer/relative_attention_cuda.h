// Attention with a relative-position bias, a sink and a gate on CUDA. Formulas and shapes: ../../SPEC.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { RELATIVE_ATTENTION_F32 = 0, RELATIVE_ATTENTION_F16 = 1, RELATIVE_ATTENTION_Q8_0 = 8, RELATIVE_ATTENTION_BF16 = 30 };  // ggml's numbers

struct RelativeAttentionCache {
    int type;
    void* data;        // [cap][kv_heads][dim]: the numbers, or the codes of Q8_0; aligned to 32 bytes
    uint16_t* scales;  // [cap][kv_heads][dim / 32], Q8_0 only
};

struct RelativeAttentionShape {
    int m, n, cap;        // tokens; positions, theirs included; rows of the cache: position p is in row p % cap
    int heads, kv_heads;  // heads a multiple of kv_heads
    int dim;              // of a head: 64, 128, 192 or 256
    int rel;              // of the relative input: a multiple of 4, at most 32
};

// All pointers below are to device memory, aligned to 16 bytes. The functions launch on `stream` and do not wait.
// They return 0, or 1 with the reason in relative_attention_cuda_error() (of the calling thread).

// attend() reads the table by distance: [rel][extent] -> [extent][rel]. Once, when the weights are loaded.
int relative_attention_cuda_table(const float* table, int rel, int extent, float* by_distance, cudaStream_t stream);

struct RelativeAttentionPrologue {
    float qk_max, rel_max, norm_eps, log_floor, log_alpha;
    const float* q_scale;  // [heads][dim]
    const float* r_scale;  // [heads][rel]
};
// q, r and gate may be changed in place (q_out = q). The keys and values go to the rows of the last m positions of the cache.
int relative_attention_cuda_prepare(const RelativeAttentionShape& s, const RelativeAttentionPrologue& a, const float* q, const float* r,
                                    const float* gate, const float* k_new, const float* v_new, float* q_out, float* r_out, float* gate_out,
                                    const RelativeAttentionCache& k, const RelativeAttentionCache& v, cudaStream_t stream);

struct RelativeAttentionScores {
    int window, extent;        // window 0: all positions
    float scale;
    const float* by_distance;  // from relative_attention_cuda_table
};
size_t relative_attention_cuda_scratch_bytes(const RelativeAttentionShape& s, const RelativeAttentionScores& a);  // for the current device
// q, gate, y: [m][heads][dim]; r: [m][heads][rel]; sink: [m][heads].
int relative_attention_cuda_attend(const RelativeAttentionShape& s, const RelativeAttentionScores& a, const float* q, const float* r,
                                   const float* sink, const float* gate, const RelativeAttentionCache& k, const RelativeAttentionCache& v,
                                   float* y, void* scratch, cudaStream_t stream);
const char* relative_attention_cuda_error();
