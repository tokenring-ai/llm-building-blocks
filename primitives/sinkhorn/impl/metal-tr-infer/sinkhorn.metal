// The Sinkhorn residual on Metal. Formulas and shapes: ../../SPEC.md.
#include <metal_stdlib>
using namespace metal;

struct PostArgs {
    uint m, hc, h;  // hc 1 to 8
    uint dst_stride, src_stride;  // comb[dst * dst_stride + src * src_stride]: (1, hc), or (hc, 1) for the transpose
};

// `post`: one thread per value of y; dispatch m * h threads.
kernel void sinkhorn_post(constant PostArgs& a [[buffer(0)]],
                          device float* streams [[buffer(1)]],        // [m][hc][h], in place
                          device const float* y [[buffer(2)]],        // [m][h]
                          device const float* post [[buffer(3)]],     // [m][hc]
                          device const float* comb [[buffer(4)]],     // [m][hc * hc]
                          uint i [[thread_position_in_grid]]) {
    const uint t = i / a.h, d = i % a.h, hc = a.hc;
    device float* st = streams + size_t(t) * hc * a.h + d;
    device const float* c = comb + size_t(t) * hc * hc;
    float prev[8];
    for (uint s = 0; s < 8; ++s) prev[s] = s < hc ? st[size_t(s) * a.h] : 0.0f;
    for (uint dst = 0; dst < hc; ++dst) {
        float acc = y[i] * post[t * hc + dst];
        for (uint src = 0; src < 8; ++src)
            if (src < hc) acc += prev[src] * c[dst * a.dst_stride + src * a.src_stride];
        st[size_t(dst) * a.h] = acc;
    }
}
