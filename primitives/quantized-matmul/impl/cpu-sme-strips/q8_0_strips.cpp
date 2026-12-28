// See q8_0_strips.h. An outer product adds 16 rows by 16 lines of digits by 4 columns to a tile of the matrix unit. Two of its
// tiles take turns with 16 lines each. After 32 columns, which share a scale, the integers are scaled and added up in float32 in the
// other two tiles: to add them up in memory took four times as long.
#include "q8_0_strips.h"

#include <arm_neon.h>
#include <arm_sme.h>

#include <cstring>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#endif

#define SME __attribute__((target("sme2")))
#define UNROLL _Pragma("GCC unroll 16")

namespace q8_0_sme {
namespace {

constexpr int ROWS = 16, BLOCK = 32;  // rows of a strip, columns that share a scale

constexpr int least(int a, int b) { return a < b ? a : b; }

inline int8x16_t narrow(const int32x4_t* c) {
    return vqmovn_high_s16(vqmovn_s16(vqmovn_high_s32(vqmovn_s32(c[0]), c[1])), vqmovn_high_s32(vqmovn_s32(c[2]), c[3]));
}

// 32 activations as one or two lines of digits: four columns every 64 bytes, as an outer product takes them. `scale` [lines].
void round_block(const float* x, int digits, int8_t* to, float* scale) {
    float32x4_t v[8], most = vdupq_n_f32(0);
    UNROLL for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(x + 4 * i), most = vmaxq_f32(most, vabsq_f32(v[i]));
    const float peak = vmaxvq_f32(most);
    float s = peak / 127.f, inverse = peak > 0 ? 127.f / peak : 0.f;
    for (int d = 0; d < digits; ++d, s *= 1 / 256.f, inverse *= 256) {
        int32x4_t c[8];
        UNROLL for (int i = 0; i < 8; ++i) {
            c[i] = vcvtnq_s32_f32(vmulq_n_f32(v[i], inverse));  // halves to even
            if (digits == 2) v[i] = vfmsq_n_f32(v[i], vcvtq_f32_s32(c[i]), s);
        }
        int32_t fours[8];
        vst1q_s8(reinterpret_cast<int8_t*>(fours), narrow(c)), vst1q_s8(reinterpret_cast<int8_t*>(fours + 4), narrow(c + 4));
        UNROLL for (int q = 0; q < 8; ++q) std::memcpy(to + size_t(q) * 4 * LINES + 4 * d, fours + q, 4);
        scale[d] = s;
    }
}

SME inline svfloat32_t halves(const uint8_t* p) __arm_streaming {  // 16 float16 numbers
    return svcvt_f32_f16_x(svptrue_b8(), svreinterpret_f16_u32(svld1uh_u32(svptrue_b8(), reinterpret_cast<const uint16_t*>(p))));
}

// Tile FROM + 2 += the integers of tile FROM, times the scales of the 16 rows and of the 16 lines. The unit's array of 64 vectors
// has row i of tile t at 4 i + t; an instruction takes four vectors 16 apart.
template <int FROM>
SME inline void add(svfloat32_t scale, const float* lines) __arm_streaming __arm_inout("za") {
    const svbool_t all = svptrue_b8();
    const svfloat32_t a = svld1rq_f32(all, lines), b = svld1rq_f32(all, lines + 4), c = svld1rq_f32(all, lines + 8), d = svld1rq_f32(all, lines + 12);
#define LINE(i) svmla_za32_f32_vg1x4(4 * i + FROM + 2, svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * i + FROM)), svcreate4_f32(svmul_lane_f32(scale, a, i), svmul_lane_f32(scale, b, i), svmul_lane_f32(scale, c, i), svmul_lane_f32(scale, d, i)));
    LINE(0) LINE(1) LINE(2) LINE(3)
#undef LINE
}

// sums [LINES][ROWS] of a strip by all lines, or by the first 16 with `half`.
__arm_new("za") __arm_locally_streaming SME void tiles(const uint8_t* codes, int k, const int8_t* q, const float* scales, bool half, float* sums) {
    const svbool_t all = svptrue_b8();
    const uint8_t* own = codes + size_t(k) * ROWS;
    svzero_za();
    for (int b = 0; b < k / BLOCK; ++b, q += BLOCK * LINES, scales += LINES, codes += BLOCK * ROWS, own += 2 * ROWS) {
        const svfloat32_t scale = halves(own);
        const auto* c = reinterpret_cast<const int8_t*>(codes);
        svzero_mask_za(0x33);  // tiles 0 and 1
        UNROLL for (int i = 0; i < BLOCK / 4; ++i) {
            const svint8_t codes4 = svld1_s8(all, c + 64 * i);
            svmopa_za32_s8_m(0, all, all, svld1_s8(all, q + 128 * i), codes4);
            if (!half) svmopa_za32_s8_m(1, all, all, svld1_s8(all, q + 128 * i + 64), codes4);
        }
        add<0>(scale, scales);
        if (!half) add<1>(scale, scales + 16);
    }
    for (int i = 0; i < 16; ++i) {
        svst1_f32(all, sums + i * ROWS, svread_hor_za32_f32_m(svdup_f32(0), all, 2, i));
        svst1_f32(all, sums + (16 + i) * ROWS, svread_hor_za32_f32_m(svdup_f32(0), all, 3, i));
    }
}

__arm_locally_streaming SME uint64_t vector_bytes() { return svcntb(); }

bool has_sme2() {
#if defined(__APPLE__)
    int v = 0;
    size_t size = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &size, nullptr, 0) == 0 && v;
#else
    return getauxval(AT_HWCAP2) >> 37 & 1;  // HWCAP2_SME2
#endif
}

}  // namespace

bool available() { return has_sme2() && vector_bytes() == 64; }

void pack(const uint8_t* W, int n, int k, uint8_t* packed) {
    std::memset(packed, 0, packed_bytes(n, k));
    for (int r = 0; r < n; ++r) {
        uint8_t* strip = packed + r / ROWS * strip_bytes(k);
        for (int b = 0; b < k / BLOCK; ++b, W += 34) {
            std::memcpy(strip + size_t(k) * ROWS + (size_t(b) * ROWS + r % ROWS) * 2, W, 2);
            for (int q = 0; q < BLOCK / 4; ++q) std::memcpy(strip + size_t(b) * BLOCK * ROWS + 64 * q + r % ROWS * 4, W + 2 + 4 * q, 4);
        }
    }
}

void mul(const uint8_t* packed, int n, int k, int digits, const float* x, int m, float* y, size_t ldy, void* scratch) {
    auto* q = static_cast<int8_t*>(scratch);
    auto* scales = reinterpret_cast<float*>(q + size_t(LINES) * k);
    const int tokens = LINES / digits;
    for (int t0 = 0; t0 < m; t0 += tokens, x += size_t(tokens) * k, y += tokens * ldy) {
        const int count = least(tokens, m - t0);  // the lines of the others hold anything, and so do their sums
        for (int b = 0; b < k / BLOCK; ++b)
            for (int t = 0; t < count; ++t) round_block(x + size_t(t) * k + b * BLOCK, digits, q + size_t(b) * BLOCK * LINES + 4 * t * digits, scales + b * LINES + t * digits);
        for (int r = 0; r < n; r += ROWS) {
            alignas(64) float sums[LINES][ROWS];
            tiles(packed + r / ROWS * strip_bytes(k), k, q, scales, count * digits <= LINES / 2, sums[0]);
            for (int t = 0; t < count; ++t) {
                float* v = sums[t * digits];
                if (digits == 2)
                    for (int i = 0; i < ROWS; ++i) v[i] += v[ROWS + i];
                std::memcpy(y + t * ldy + r, v, size_t(least(ROWS, n - r)) * 4);
            }
        }
    }
}

}  // namespace q8_0_sme
