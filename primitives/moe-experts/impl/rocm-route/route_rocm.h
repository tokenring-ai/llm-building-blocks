// Routing to experts on ROCm: `route` and `route_table`. Formulas and shapes: ../../SPEC.md. All pointers are device memory.
// A call queues one kernel on `stream` and returns: 0, or nonzero with the reason in moe_route_rocm_error(). No scratch memory.
#pragma once
#include <hip/hip_runtime.h>

const char* moe_route_rocm_error();  // of the last failed call on this thread

// logits [m][n] -> idx [m][k] and weight [m][k], the best expert first. `score`: 0 softmax, 1 sigmoid, 2 square root of the
// softplus, 3 sigmoid with the bias added to the logits. `bias` [n] may be null. n: at most 1024.
int moe_route_rocm(const float* logits, const float* bias, int m, int n, int k, int score, bool norm, float eps, float scale,
                   int* idx, float* weight, hipStream_t stream);

// idx[t] = table[tokens[t]], and the weights of those experts. table [rows][k], tokens [m]; `score`: 1 or 2.
// A token outside 0 .. rows - 1 gets idx -1 and weight 0. The entries of `table` must be experts: that is not checked.
int moe_route_rocm_table(const float* logits, const int* table, int rows, const int* tokens, int m, int n, int k, int score, bool norm,
                         float eps, float scale, int* idx, float* weight, hipStream_t stream);
