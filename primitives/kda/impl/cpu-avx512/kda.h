// Kimi Delta Attention's recurrence for one head on one thread, AVX-512F. No allocation, no global
// state. Formulas: ../../SPEC.md. Heads are independent: callers split them over their own threads.
// Calls that split a sequence at multiples of four tokens give the same bits as one call; other splits
// differ by rounding.
#pragma once
#include <cstddef>

namespace kda_avx512 {

constexpr int MAX_DK = 256;

bool available();  // this CPU has AVX-512F

// m tokens of one head. state [dk][dv] is read and written. From one token to the next, q, k and g
// are `ldk` floats apart, v and y `ldv`, and beta `ldb`: heads * dk, heads * dv and heads for the
// tensors of SPEC.md. dk is at most MAX_DK, dv anything. Subnormal numbers count as zero inside.
void scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta, float* y,
          int m, int dk, int dv, size_t ldk, size_t ldv, size_t ldb, float qk_eps);

}  // namespace kda_avx512
