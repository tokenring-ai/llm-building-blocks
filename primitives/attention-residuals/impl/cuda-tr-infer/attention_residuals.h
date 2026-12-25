// Block attention residuals on CUDA. Formulas and layouts: ../../SPEC.md. All pointers are device memory. Each call queues
// kernels on `stream` and returns: 0, or nonzero with the reason in attention_residuals_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { AR_MAX_SOURCES = 16, AR_MAX_READS = 4, AR_MAX_RANK = 1024 };

// `reads` reads of the same slots for each of m tokens, each with a query of its own.
typedef struct {
    const float* slots;            // [m][n_slots][h]
    int m, n_slots, h;
    int n_src, src[AR_MAX_SOURCES];  // the slots that are read
    int reads;
    const float* q[AR_MAX_READS];  // [h] each
    float scale, eps;
    int normalize_values;          // 0: a read adds up the slots themselves. merge_bf16 always normalises.
} ar_read;

// The merge's part of one read. bfloat16 matrices.
typedef struct {
    const float* dest;      // [m][h]; reads may share one
    const uint16_t* down;   // [rank][2 h], on a 16-byte boundary
    const uint16_t *forget, *gain;  // [h][rank], likewise
} ar_gate;

extern "C" {
const char* attention_residuals_error();  // of the last failed call on this thread

// out[r] [m][h]: what read r gives.
int attention_residuals_read(const ar_read* r, float* const* out, cudaStream_t stream);
// The same, normalised again and times norm[r] [h].
int attention_residuals_read_norm(const ar_read* r, const float* const* norm, float* const* out, cudaStream_t stream);

// out[r] [m][h], which may be gate[r].dest unless reads share it. scratch: on a 256-byte boundary, and another one for each call
// that may overlap.
size_t attention_residuals_merge_scratch_bytes(int m, int h, int rank, int reads);  // on the current device
int attention_residuals_merge_bf16(const ar_read* r, const ar_gate* gate, int rank, float* const* out, void* scratch, cudaStream_t stream);
}
