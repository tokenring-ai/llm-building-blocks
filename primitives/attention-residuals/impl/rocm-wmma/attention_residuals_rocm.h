// Block attention residuals on ROCm. Formulas and shapes: ../../SPEC.md. All pointers are device memory, aligned to their
// numbers. Each call queues its kernels on `stream` and returns 0, or nonzero with the reason in
// attention_residuals_rocm_error(). Nothing is allocated; the caller brings the scratch memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

typedef struct {
    const float* slots;  // [m][slots][h]
    const float* q;      // [reads][h]
    int m, n_slots, h;   // h at most 32768
    int n_src, reads;    // 1 to 16, 1 to 4
    int src[16];
    float scale, eps;
} arr_read;

typedef struct {
    const float* dest;                      // [dests][m][h]
    const uint16_t *down, *forget, *gain;  // bfloat16 [reads][rank][2 h], [reads][h][rank], [reads][h][rank]
    int rank, dests;                        // dests: 1 or reads
} arr_gate;

extern "C" {
const char* attention_residuals_rocm_error();  // of the last failed call on this thread

// read, or with `norm` [reads][h] read_norm. out: [reads][m][h]
int attention_residuals_rocm_read(const arr_read* r, int normalize_values, const float* norm, float* out, hipStream_t stream);

// merge_bf16. Calls that may run at the same time need scratch memory of their own.
size_t attention_residuals_rocm_scratch_bytes(const arr_read* r, const arr_gate* g);
int attention_residuals_rocm_merge(const arr_read* r, const arr_gate* g, float* merged, void* scratch, hipStream_t stream);
}
