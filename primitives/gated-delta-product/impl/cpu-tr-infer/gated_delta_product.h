// The Gated Delta Product recurrence on one thread, AVX-512F. No allocation, no global state.
// Shapes and formulas: ../../SPEC.md. No alignment is needed.
#pragma once
#include <cstddef>

namespace gated_delta_product_serial {

bool available();  // this CPU has AVX-512F

struct Args {
    const float* q;     // [m][nk][dk]
    const float* k;     // [m][nk][nh][dk]
    const float* v;     // [m][nv][nh][dv]
    const float* g;     // [m][nv], the log of the decay, 0 or less
    const float* beta;  // [m][nv][nh]
    float* state;       // [nv][dk][dv], in place
    float* y;           // [m][nv][dv]
    int m, nk, nv, nh, dk, dv;
    bool periodic;  // value head h reads key head h % nk; otherwise h / (nv / nk)
    bool l2norm;    // q and k are divided by sqrt(|x|^2 + eps) first
    float eps;
};

size_t scratch_floats(int nh, int dk, int dv);

// All m tokens for the key heads [key0, key1) and the value heads that read them. Threads may split a
// call by key head, each with its own scratch of scratch_floats(nh, dk, dv) floats. Subnormal numbers are
// flushed to zero inside; the caller's floating-point mode is restored before it returns.
void delta(const Args& a, int key0, int key1, float* scratch);

}  // namespace gated_delta_product_serial
