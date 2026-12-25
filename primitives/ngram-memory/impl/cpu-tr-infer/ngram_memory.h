// N-gram memory on one CPU thread. Shapes and formulas: ../../SPEC.md. No alignment is needed and nothing past the end of a
// row is touched. Everything but hash() needs AVX-512F: the caller checks available() first.
#pragma once
#include <cstdint>

namespace ngram_memory_cpu {

constexpr int MAX_KERNEL = 32;

bool available();  // AVX-512F

struct Hash {
    const int32_t* token_map;               // [vocab]
    const int64_t *mult, *sizes, *offsets;  // [ngram], [(ngram - 1) * heads] twice
    int vocab, ngram, heads;
    int64_t fill;
    int32_t stop;  // -1: none
    bool sticky;
};
// `tokens` [past + m]; writes `rows` [m][(ngram - 1) * heads] and, unless null, `live` [m].
void hash(const Hash& p, const int32_t* tokens, int past, int m, int32_t* rows, uint8_t* live);

// `rows` [m][cols][dim], `weight` [cols][dim], `out` [m][cols * dim], which may be `rows`.
void lookup_norm(const float* rows, const float* weight, int m, int cols, int dim, float eps, float* out);

struct Gate {
    const float *key_norm, *query_norm;  // [hc][h]
    float eps;
    int zero_sign;  // 0 or 1
};
// `streams` [m][hc][h] is changed in place; `key` [m][hc][h], `value` [m][h], `live` [m] or null if all are.
void inject(float* streams, const float* key, const float* value, const uint8_t* live, int m, int hc, int h, const Gate& g);

struct Normed {
    const float *key_bias, *value_bias, *value_gain, *offset;  // [hc][h], [h], [h], [hc][h]
};
void inject_norm(float* streams, const float* key, const float* value, const uint8_t* live, int m, int hc, int h, const Gate& g, const Normed& n);

struct Conv {
    const float *weight, *norm;  // [hc][h][kernel], [hc][h]
    int kernel, dilation;        // kernel 2 to 32
    float* history;              // [(kernel - 1) * dilation][hc][h], changed in place
};
// `scratch` [m][hc]: what a token's value is scaled by for the filter, to be used by later tokens.
void inject_conv(float* streams, const float* key, const float* value, int m, int hc, int h, const Gate& g, const Conv& c, float* scratch);

}  // namespace ngram_memory_cpu
