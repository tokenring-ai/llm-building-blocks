// Greedy tokens of a drafter's logits on CUDA. Formulas and byte layouts: ../../SPEC.md. All pointers are device memory.
// A call queues kernels on `stream` and returns: 0, or nonzero with the reason in draft_head_cuda_error(). Nothing is allocated.
//
// `scratch` must be zero before its first use, and every call leaves it zero. Two calls that may overlap need two.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum { DH_Q8_0 = 8, DH_BF16 = 30 };  // ggml's numbers

typedef struct {
    int format, v, r, k;  // tokens, rank (a multiple of 32, at most 1024), width of the hidden states
    const uint16_t* W1;   // bfloat16 [vocabulary][r], 16-byte aligned
    const void* W2;       // [v][r], bfloat16 (16-byte aligned) or GGUF's Q8_0
    const int* ids;       // null, or [v]: the vocabulary's number of each token
    const float* conf;    // [k + r], or null: no confidence is written
    float conf_bias;      // a host value
} dh_head;

extern "C" {
const char* draft_head_cuda_error();  // of the last failed call on this thread

// For b sequences, or m rows.
size_t draft_head_cuda_scratch_bytes(int b);

// logits [b][steps][v], hidden [b][steps][k], first [b] -> token, logit and confidence [b][steps]. One kernel a step.
int draft_head_cuda_markov(const dh_head* h, const float* logits, const float* hidden, const int* first, int b, int steps, int* token, float* logit,
                           float* confidence, void* scratch, cudaStream_t stream);

// logits [m][v], rows `ldl` floats apart -> token [m]. `ids`: null, or [v]. One kernel.
int draft_head_cuda_argmax(const float* logits, size_t ldl, int m, int v, const int* ids, int* token, void* scratch, cudaStream_t stream);
}
