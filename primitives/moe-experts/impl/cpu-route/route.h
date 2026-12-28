// Routing to experts on one thread, AVX-512: `route` and `route_table`. Formulas and shapes: ../../SPEC.md.
// No allocation, no global state. Several threads share out the tokens.
#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_route_avx512 {

enum Score { SOFTMAX = 0, SIGMOID = 1, SQRT_SOFTPLUS = 2, SIGMOID_LOGIT_BIAS = 3 };

bool available();  // this CPU has AVX-512F

size_t scratch_floats(int n);

// logits [m][n] -> idx [m][k] and weight [m][k], the best expert first. `bias` [n] may be null. `scratch`: scratch_floats(n).
void route(const float* logits, const float* bias, int m, int n, int k, Score score, bool norm, float eps, float scale, int32_t* idx,
           float* weight, float* scratch);

// idx[t] = table[tokens[t]], and the weights of those experts. table [rows][k], tokens [m]; `score`: SIGMOID or SQRT_SOFTPLUS.
// A token outside 0 .. rows - 1 gets idx -1 and weight 0; returns how many there were. The entries of `table` must be experts:
// that is not checked.
int route_table(const float* logits, const int32_t* table, int rows, const int32_t* tokens, int m, int n, int k, Score score, bool norm,
                float eps, float scale, int32_t* idx, float* weight);

}  // namespace moe_route_avx512
