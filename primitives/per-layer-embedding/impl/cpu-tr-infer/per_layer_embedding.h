// Per-layer embeddings from a token table on one CPU thread. Shapes and formulas: ../../SPEC.md. No alignment is needed and
// nothing past the end of a row is touched. Needs AVX-512F: the caller checks available() first.
#pragma once

namespace per_layer_embedding_cpu {

bool available();  // AVX-512F

// `projected` and `out` [m][layers][dim], which may be the same; `rows` the same shape, or null for no table; `gain` [dim].
void inputs(const float* projected, const float* rows, const float* gain, int m, int layers, int dim, int hidden, float eps, float* out);

// `a` and `out` [m][dim], which may be the same; `inputs` [m][layers][dim].
void gate(const float* a, const float* inputs, int m, int layers, int dim, int layer, float* out);

// `x` [m][h] is changed in place; `y` [m][h], `norm` [h].
void add(float* x, const float* y, const float* norm, int m, int h, float eps, float scale);

}  // namespace per_layer_embedding_cpu
