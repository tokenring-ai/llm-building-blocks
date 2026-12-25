// The sparse attention index for few heads on one thread, AVX-512F and BMI2.
// It is right for any number of heads, but made for up to 8: from about 16, ../cpu-avx512 is faster.
// No allocation, no global state.
// Shapes and formulas: ../../SPEC.md. Any m, n, heads, dim and k from 1 up. Callers split tokens over
// their own threads, in runs of a multiple of 8 where they can: 8 tokens share each read of the keys.
//
// `scratch` holds as many floats as the function beside it says; its contents do not matter.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sparse_index_heads {

bool available();  // this CPU has AVX-512F and BMI2

// q [m][heads][dim], w [m][heads], keys [n][dim], visible [m]; scores [m][n]
size_t score_scratch(int heads, int dim);
void score(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads, int dim,
           float scale, float* scores, float* scratch);

// scores [m][n], visible [m]; idx [m][k]
size_t select_scratch(int n);
void select(const float* scores, const int32_t* visible, int m, int n, int k, int32_t* idx, float* scratch);

// Both in one, without a score matrix for all of m.
size_t index_scratch(int n, int heads, int dim);
void index(const float* q, const float* w, const float* keys, const int32_t* visible, int m, int n, int heads, int dim,
           int k, float scale, int32_t* idx, float* scratch);

}  // namespace sparse_index_heads
