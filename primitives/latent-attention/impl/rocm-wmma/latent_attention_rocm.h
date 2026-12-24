// Multi-head latent attention on ROCm. Formulas and shapes: ../../SPEC.md. All pointers are device memory at a multiple of
// 16 bytes. A call queues kernels on `stream` and returns: 0, or nonzero with the reason in latent_attention_rocm_error().
// Nothing is allocated.
//
// Limits: latent a multiple of 8 up to 512, rope a multiple of 8 up to 64 (0 is allowed). The GPU needs WMMA and 32-lane
// waves (RDNA3).
#pragma once
#include <cstddef>
#include <hip/hip_runtime.h>

enum { LATENT_ATTENTION_FLOAT32, LATENT_ATTENTION_FLOAT16, LATENT_ATTENTION_BFLOAT16 };  // what c and kr hold

struct LatentAttentionShape {
    int m, n;  // new tokens, cached positions
    int heads, latent, rope;
    int cache;  // one of the types above
    int k;      // `indexed`: the length of the lists; 0 for `dense`
    float scale;
};

const char* latent_attention_rocm_error();  // of the last failed call on this thread

// Bytes of `scratch`. Two calls that may overlap need two.
size_t latent_attention_rocm_scratch_bytes(const LatentAttentionShape& s);

// ql [m][heads][latent], qr [m][heads][rope], c [n][latent], kr [n][rope]; y [m][heads][latent].
// With s.k == 0, token t is position n - m + t and reads the rows up to its own (`idx` is not used). Otherwise it reads the
// rows idx[t][0 .. k-1] up to the first negative entry.
int latent_attention_rocm(const LatentAttentionShape& s, const float* ql, const float* qr, const void* c, const void* kr,
                          const int* idx, float* y, void* scratch, hipStream_t stream);
