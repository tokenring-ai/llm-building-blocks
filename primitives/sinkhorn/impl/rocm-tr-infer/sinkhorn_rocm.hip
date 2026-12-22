// The Sinkhorn residual on ROCm. Formulas and shapes: ../../SPEC.md; interface: sinkhorn_rocm.h.
#include "sinkhorn_rocm.h"

#include <string>

namespace {

thread_local std::string g_err;

__global__ void k_hc_post(float* streams, const float* y, const float* post, const float* comb, int hc, int h, int m,
                          int ds, int ss) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= size_t(m) * h) return;
    const int t = int(i / h), d = int(i % h);
    float* st = streams + size_t(t) * hc * h;
    const float* c = comb + size_t(t) * hc * hc;
    float prev[8];
    for (int s = 0; s < hc; ++s) prev[s] = st[size_t(s) * h + d];
    for (int dst = 0; dst < hc; ++dst) {
        float acc = y[i] * post[t * hc + dst];
        for (int src = 0; src < hc; ++src) acc += prev[src] * c[dst * ds + src * ss];
        st[size_t(dst) * h + d] = acc;
    }
}

}  // namespace

extern "C" const char* sinkhorn_rocm_error() { return g_err.c_str(); }

extern "C" int sinkhorn_rocm_post(float* streams, const float* y, const float* post, const float* comb, int hc, int h,
                                  int ds, int ss, int m, hipStream_t stream) {
    if (hc < 1 || hc > 8) return g_err = "1 to 8 streams", 1;
    k_hc_post<<<unsigned((size_t(m) * h + 255) / 256), 256, 0, stream>>>(streams, y, post, comb, hc, h, m, ds, ss);
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (g_err = hipGetErrorString(e), 1);
}
