// The Gated DeltaNet recurrence on one thread of an Arm CPU, NEON. No allocation, no global state.
// Shapes and formulas: ../../SPEC.md. No alignment is needed.
#pragma once
#include <cstddef>

namespace gated_deltanet_neon {

struct Args {
    const float *q, *k;     // [m][nk][dk]
    const float* v;         // [m][nv][dv]
    const float *g, *beta;  // [m][nv]; g is the log of the decay, 0 or less
    float* state;           // [nv][dk][dv], in place
    float* y;               // [m][nv][dv]
    int m, nk, nv, dk, dv;
    bool periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    bool l2norm;    // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

size_t scratch_floats(int dk);

// All m tokens for the key heads [key0, key1) and the value heads that read them. Threads may split a call by key head, each with
// its own scratch of scratch_floats(dk) floats.
void delta(const Args& a, int key0, int key1, float* scratch);

}  // namespace gated_deltanet_neon
