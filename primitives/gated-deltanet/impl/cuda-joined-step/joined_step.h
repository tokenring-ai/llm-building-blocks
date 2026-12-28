// A Gated DeltaNet layer between its input and its output projection, in one kernel, on CUDA: `step` of ../../SPEC.md for heads of 128 keys
// by 128 values and a convolution over 4 tokens. Meant for decoding: tokens are taken one after the other.
//
// All pointers are device memory and all numbers float32. The tokens of all sequences lie together: a sequence has `count` rows from row
// `first` on, in `qkv`, `z`, `alpha`, `b` and `out` alike. No two sequences may share a history or a state.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

struct GatedDeltaNetSequence {
    float* history;  // [3][channels], the oldest token first; in place
    float* state;    // [nv][128 keys][128 values], in place
    int first, count;
};

struct GatedDeltaNetStep {
    const float* qkv;                        // [rows][channels], channels = (2 nk + nv) * 128
    const float* z;                          // [rows][nv][128]
    const float *alpha, *b;                  // [rows][nv]
    const float* conv;                       // [channels][4], the oldest token first
    const float *a, *dt;                     // [nv]; a = -exp(A_log)
    const float* norm;                       // [128]
    float* out;                              // [rows][nv][128]
    const GatedDeltaNetSequence* sequences;  // [n]
    int n, nk, nv;                           // nv a multiple of nk
    int most;                                // the largest `count`
    int periodic;                            // value head h reads key head h % nk; otherwise h / (nv / nk)
    float eps, eps_out;
    // The kernel may be let in while the last blocks of the one before it in the stream still run (dependent launch, compute capability 9.0
    // and later). It then reads sequences, histories, states, conv, a and dt at once and waits for the rest: 1 only if the kernel before
    // writes none of these, as an input projection does not. A second step on the same states right after the first needs 0.
    int early;
};

extern "C" {
const char* gated_deltanet_step_error();  // of the last failed call on this thread

// `scratch`, 16-byte aligned, must be all zero before the first call, and its first gated_deltanet_step_counter_bytes are so again after
// each. Calls that may overlap need one each.
size_t gated_deltanet_step_scratch_bytes(int n, int nk, int nv);
size_t gated_deltanet_step_counter_bytes(int n, int nk, int nv);

// Queues one kernel on `stream` and returns: 0, or nonzero with the reason in gated_deltanet_step_error(). conv, z, norm and out are aligned
// to 16 bytes. Picks one of the two below: `quarters` if `most` is 1 and n at most GATED_DELTANET_QUARTERS_TO.
#define GATED_DELTANET_QUARTERS_TO 1
int gated_deltanet_step(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream);

// One block for 32 of the 128 columns of a head. One token a sequence only.
int gated_deltanet_step_quarters(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream);
// One block for a head, any number of tokens.
int gated_deltanet_step_heads(const GatedDeltaNetStep* s, void* scratch, cudaStream_t stream);
}
