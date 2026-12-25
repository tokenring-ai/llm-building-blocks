// Attention over lists of positions (`attend` of Qwen's sparse attention) for prompts, on the tensor cores of NVIDIA
// Thor (sm_110a). Formulas and shapes: ../../SPEC.md. Heads of 256 channels; a cache of float16 or Q8_0.
// All pointers are device memory. Each call queues kernels on `stream` and returns: 0, or nonzero with the reason in
// qsa_tcgen05_error(). Nothing is allocated.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

struct QsaTcgen05Cache {
    int type;                // ggml's numbers: 1 float16, 8 Q8_0
    const void* data;        // [cap][kv_heads][256]: the numbers on a 16-byte boundary, or the codes of Q8_0 on one of 8
    const uint16_t* scales;  // [cap][kv_heads][8], Q8_0 only
};

struct QsaTcgen05Args {
    const float* q;  // [m][heads][256]
    QsaTcgen05Cache keys, values;
    const int* idx;  // [m][k], ascending, with -1 behind
    int m, k, heads, kv_heads;
    float scale;
    float* y;  // [m][heads][256]
};

extern "C" {
const char* qsa_tcgen05_error();  // of the last failed call on this thread

// Whether the current device and this binary have the instructions.
bool qsa_tcgen05_available();

// Picks one of the two below by the numbers of tokens and heads. `scratch`: qsa_tcgen05_scratch_bytes(), on a 16-byte boundary;
// two calls that may overlap need two.
size_t qsa_tcgen05_scratch_bytes(int m, int k, int heads, int kv_heads);
int qsa_tcgen05_attend(const QsaTcgen05Args* a, void* scratch, cudaStream_t stream);

// Neighbouring tokens together: 128 / (heads / kv_heads) of them, 16 at most, read the union of their lists once. The more their
// lists have in common the faster. 8 to 128 query heads to a head of the cache, and keys and values of one type.
// With 24 heads on 2 and lists of 2048, it is faster than qsa_tcgen05_attend_rows() from 64 tokens on while a union is
// up to about 4 times as long as a list, at 40 tokens up to about 1.9 times (Q8_0: 1.5). Over real text tr-infer saw 1.9 to 2.3.
size_t qsa_tcgen05_union_scratch_bytes(int m, int k, int heads, int kv_heads);
int qsa_tcgen05_attend_union(const QsaTcgen05Args* a, void* scratch, cudaStream_t stream);
// Each token by itself, with the tensor cores' older instructions. Any numbers of heads and tokens.
int qsa_tcgen05_attend_rows(const QsaTcgen05Args* a, cudaStream_t stream);
}
