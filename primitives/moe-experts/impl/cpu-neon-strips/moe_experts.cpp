// See moe_experts.h.
#include "moe_experts.h"

#include <cstring>

#include "arm_cpu.h"

namespace moe_strips {
namespace {

inline int least(int a, int b) { return a < b ? a : b; }

// 2^e in two factors, so that both and the result may be small or infinite; e from -254 to 254
INLINE float32x4_t times_power(float32x4_t v, float32x4_t e) {
    const int32x4_t all = vcvtq_s32_f32(e), half = vshrq_n_s32(all, 1);
    const auto power = [](int32x4_t p) { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(p, vdupq_n_s32(127)), 23)); };
    return vmulq_f32(vmulq_f32(v, power(half)), power(vsubq_s32(all, half)));
}
// v = e ln 2 + r; gives r and e
INLINE float32x4_t reduce(float32x4_t v, float32x4_t* e) {
    *e = vrndnq_f32(vmulq_n_f32(v, 1.44269504f));
    return vfmsq_n_f32(vfmsq_n_f32(v, *e, 0.693145752f), *e, 1.42860677e-6f);  // ln 2 in two parts
}
template <int N>
INLINE float32x4_t taylor(float32x4_t r, const float (&c)[N]) {  // |r| < 0.35
    float32x4_t p = vdupq_n_f32(1.f / 5040);
    UNROLL for (int i = 0; i < N; ++i) p = vfmaq_f32(vdupq_n_f32(c[i]), p, r);
    return p;
}
// silu(g) * u
INLINE float32x4_t gated(float32x4_t g, float32x4_t u) {
    float32x4_t e;
    const float32x4_t r = reduce(vmaxq_f32(vminq_f32(vnegq_f32(g), vdupq_n_f32(128)), vdupq_n_f32(-128)), &e);
    const float32x4_t power = times_power(taylor(r, {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f, 1.f}), e);
    return vmulq_f32(vdivq_f32(g, vaddq_f32(vdupq_n_f32(1), power)), u);
}
// (limit tanh(max(u, 0) / limit))^2; tanh(z) = -d / (2 + d) with d = exp(-2 z) - 1
INLINE float32x4_t clamped_relu2(float32x4_t u, float limit) {
    float32x4_t e;
    const float32x4_t r = reduce(vmaxq_f32(vmulq_n_f32(vmaxq_f32(u, vdupq_n_f32(0)), -2.f / limit), vdupq_n_f32(-128)), &e);
    const float32x4_t p = taylor(r, {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f});
    const float32x4_t less = vfmaq_f32(r, vmulq_f32(p, r), r), power = times_power(vdupq_n_f32(1), e);  // exp(r) - 1
    const float32x4_t d = vfmaq_f32(vsubq_f32(power, vdupq_n_f32(1)), less, power);
    const float32x4_t v = vmulq_n_f32(vdivq_f32(d, vaddq_f32(vdupq_n_f32(2), d)), -limit);
    return vmulq_f32(v, v);
}

struct Scratch {
    int32_t *start, *pick;     // where each expert's picks end [n + 1]; t k + j, by expert [m k]
    float *x, *g, *u, *d;      // of up to TOKENS picks: hidden states, gate and up, down
    void* rounded;
    size_t bytes;
};
Scratch carve(const Experts& e, int m, void* memory) {
    size_t at = 0;
    const auto take = [&](size_t bytes) -> char* {  // null if only the size is asked for
        const size_t was = at;
        at += aligned(bytes);
        return memory ? static_cast<char*>(memory) + was : nullptr;
    };
    const auto floats = [&](int columns) { return reinterpret_cast<float*>(take(size_t(TOKENS) * columns * 4)); };
    Scratch s;
    s.start = reinterpret_cast<int32_t*>(take((size_t(e.n) + 1) * 4)), s.pick = reinterpret_cast<int32_t*>(take(size_t(m) * e.k * 4));
    s.x = floats(e.h), s.g = floats(e.ffn), s.u = floats(e.ffn), s.d = floats(e.h);
    const size_t in = rounded_bytes(Strips({e.how, e.ffn, e.h}), e.h), out = rounded_bytes(Strips({e.how, e.h, e.ffn}), e.ffn);
    s.rounded = take(in > out ? in : out);
    s.bytes = at;
    return s;
}

}  // namespace

bool has_products(const Weights& how, int h, int ffn) { return !is_fp8(how.type) && supported({how, ffn, h}) && supported({how, h, ffn}); }

size_t scratch_bytes(const Experts& e, int m) { return carve(e, m, nullptr).bytes; }

void experts(const Experts& e, const int32_t* idx, const float* weight, const float* x, int m, float* y, void* scratch, bool i8mm) {
    const Scratch s = carve(e, m, scratch);
    const Layout in(e.how, e.ffn, e.h), out(e.how, e.h, e.ffn);
    const Strips of_in(in), of_out(out);
    const size_t picks = size_t(m) * e.k;
    const auto valid = [&](size_t p) { return idx[p] >= 0 && idx[p] < e.n; };
    std::memset(y, 0, size_t(m) * e.h * 4);
    std::memset(s.start, 0, (size_t(e.n) + 1) * 4);
    for (size_t p = 0; p < picks; ++p)
        if (valid(p)) ++s.start[idx[p] + 1];
    for (int i = 0; i < e.n; ++i) s.start[i + 1] += s.start[i];
    for (size_t p = 0; p < picks; ++p)
        if (valid(p)) s.pick[s.start[idx[p]]++] = int32_t(p);
    int at = 0;
    for (int expert = 0; expert < e.n; ++expert)
        while (at < s.start[expert]) {
            const int count = least(TOKENS, s.start[expert] - at);
            const int32_t* pick = s.pick + at;
            at += count;
            const float* rows = x + size_t(pick[0] / e.k) * e.h;
            if (count > 1) {
                for (int i = 0; i < count; ++i) std::memcpy(s.x + size_t(i) * e.h, x + size_t(pick[i] / e.k) * e.h, size_t(e.h) * 4);
                rows = s.x;
            }
            const Rounded a = round(of_in, e.h, rows, count, s.rounded, i8mm);
            multiply(in, e.up + expert * of_in.bytes, a, s.u);
            const size_t values = size_t(count) * e.ffn;
            if (e.limit > 0) {
                for (size_t i = 0; i < values; i += 4) vst1q_f32(s.u + i, clamped_relu2(vld1q_f32(s.u + i), e.limit));
            } else {
                multiply(in, e.gate + expert * of_in.bytes, a, s.g);
                for (size_t i = 0; i < values; i += 4) vst1q_f32(s.u + i, gated(vld1q_f32(s.g + i), vld1q_f32(s.u + i)));
            }
            multiply(out, e.down + expert * of_out.bytes, round(of_out, e.ffn, s.u, count, s.rounded, i8mm), s.d);
            for (int i = 0; i < count; ++i) {
                float* to = y + size_t(pick[i] / e.k) * e.h;
                const float* d = s.d + size_t(i) * e.h;
                for (int j = 0; j < e.h; j += 4) vst1q_f32(to + j, vfmaq_n_f32(vld1q_f32(to + j), vld1q_f32(d + j), weight[pick[i]]));
            }
        }
}

}  // namespace moe_strips
