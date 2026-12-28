// A Gated DeltaNet layer between its input and its output projection on one thread, AVX-512F: `step` of ../../SPEC.md, any sizes, 2 to 8 taps.
// No allocation, no global state, no alignment needed. All numbers are float32.
#pragma once
#include <cstddef>

namespace gated_deltanet_step_avx512 {

bool available();  // this CPU has AVX-512F

struct Args {
    const float* qkv;          // [m][channels], channels = 2 nk dk + nv dv
    const float* z;            // [m][nv][dv]
    const float *alpha, *b;    // [m][nv]
    const float* conv;         // [channels][taps], the oldest token first
    const float *a, *dt;       // [nv]; a = -exp(A_log)
    const float* norm;         // [dv]
    float* history;            // [taps - 1][channels], the oldest token first; in place
    float* state;              // [nv][dk][dv], in place
    float* out;                // [m][nv][dv]
    int m, nk, nv, dk, dv, taps;
    bool periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    float eps, eps_out;
};

size_t scratch_floats(int dk, int dv);

// One sequence, all m tokens, for the key heads [key0, key1) and the value heads that read them. Threads may split a call by key head, each
// with its own scratch. Subnormal numbers are flushed to zero inside; the caller's floating-point mode is restored before it returns.
void step(const Args& a, int key0, int key1, float* scratch);

}  // namespace gated_deltanet_step_avx512
