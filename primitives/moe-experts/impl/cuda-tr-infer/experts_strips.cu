// SPDX-License-Identifier: MIT
// experts and experts_f16 with weights in FP8, MXFP4 or grouped integers, from the strips of strips.h, as tr-infer runs them.
//
// Few picks: every pick by itself, a block for each strip of 16 rows, in float32.
// More: a plan on the card sorts the picks by expert and cuts each expert's picks into items of at most 64. `experts` takes
// items of up to 8 picks a strip at a time, decoded once for all of them, and larger ones on the bfloat16 tensor cores with each
// activation as the sum of three bfloat16. `experts_f16` takes all items on the float16 tensor cores.
#include "moe_tr_infer.h"
#include "strips_launch.h"

#include <algorithm>

using namespace moe_strips;
using namespace moe_tr;

namespace {

constexpr int SINGLE = 64;  // picks up to which `experts` makes no plan

// g = silu(g) * u
__global__ void __launch_bounds__(256) gate_values(float* __restrict__ g, const float* __restrict__ u, size_t count) {
    WAIT_FOR_PREVIOUS();
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += size_t(gridDim.x) * 256) g[i] = g[i] / (1.f + expf(-g[i])) * u[i];
}

// u = (limit * tanh(max(u, 0) / limit))^2
__global__ void __launch_bounds__(256) relu2_values(float* __restrict__ u, size_t count, float limit) {
    WAIT_FOR_PREVIOUS();
    for (size_t i = size_t(blockIdx.x) * 256 + threadIdx.x; i < count; i += size_t(gridDim.x) * 256) {
        const float v = limit * tanhf(fmaxf(u[i], 0.f) / limit);
        u[i] = v * v;
    }
}

struct Scratch {
    int most;  // the most items there can be
    int *sorted, *total;
    Item* items;
    float *act, *up, *out;
    __half *x16, *act16;
    float *x_back, *act_back;
    size_t bytes;
    Scratch(void* base, int n, int k, int h, int ffn, int m, bool f16) {
        const size_t picks = size_t(m) * k;
        most = int(std::min<size_t>(n, picks) + picks / ITEM);
        Pieces p{reinterpret_cast<uintptr_t>(base)};
        sorted = p.take<int>(picks), total = p.take<int>(1), items = p.take<Item>(most);
        act = p.take<float>(picks * ffn), up = p.take<float>(picks * ffn), out = p.take<float>(picks * h);
        x16 = p.take<__half>(f16 ? size_t(m) * h : 0), x_back = p.take<float>(f16 ? m : 0);
        act16 = p.take<__half>(f16 ? picks * ffn : 0), act_back = p.take<float>(f16 ? picks : 0);
        bytes = p.used;
    }
};

}  // namespace

extern "C" size_t moe_tr_experts_strips_scratch(int n, int k, int h, int ffn, int m, int f16) {
    return Scratch(nullptr, n, k, h, ffn, m, f16 != 0).bytes;
}

extern "C" int moe_tr_experts_strips(const Weights* w, const uint8_t* gate, const uint8_t* up, const uint8_t* down, int n, int h, int ffn,
                                     const int* idx, const float* weight, int k, const float* x, int m, float limit, int f16, float* y, void* scratch,
                                     cudaStream_t stream) {
    return guarded([&] {
        const Layout wide(*w, ffn, h), narrow(*w, h, ffn);
        if (!supported(wide) || !supported(narrow)) throw std::runtime_error("no such weights");
        if (n < 1 || n > MAX_EXPERTS || k < 1 || m < 1) throw std::runtime_error("n to 512");
        const Card c = card();
        if (c.major < 8) throw std::runtime_error("needs compute capability 8.0");
        const Scratch s(scratch, n, k, h, ffn, m, f16 != 0);
        const int picks = m * k, code = code_of(*w);
        const bool planned = f16 || picks > SINGLE;
        if (planned && s.most > 65535) throw std::runtime_error("too many picks for one call: split the batch");
        Plan plan{nullptr, nullptr, nullptr, idx, n};
        if (planned) {
            launch(c, make_plan, 1, 512, 0, stream, idx, picks, n, s.sorted, s.items, s.total);
            plan.items = s.items, plan.picks = s.sorted, plan.total = s.total;
        }
        const auto product = [&](const Work& work, int matrices, const float* in, int inputs, __half* in16, float* back) {
            const Run r{c, stream, work, dim3(1, planned ? s.most : picks, matrices), plan};
            if (f16) {
                launch(c, round_f16, inputs, 256, 0, stream, in, work.w[0].columns, in16, back);
                tiles_f16(r, code, in16, back);
                return;
            }
            few(r, code, in);
            if (planned) tiles(r, code, in);
        };
        const size_t values = size_t(picks) * ffn;
        const auto blocks = unsigned(std::min<size_t>((values + 255) / 256, 8192));
        if (limit > 0.f) {
            product(Work{{Stack::of(wide, up), Stack::of(wide, up)}, {s.act, s.act}, k}, 1, x, m, s.x16, s.x_back);
            launch(c, relu2_values, blocks, 256, 0, stream, s.act, values, limit);
        } else {
            product(Work{{Stack::of(wide, gate), Stack::of(wide, up)}, {s.act, s.up}, k}, 2, x, m, s.x16, s.x_back);
            launch(c, gate_values, blocks, 256, 0, stream, s.act, s.up, values);
        }
        product(Work{{Stack::of(narrow, down), Stack::of(narrow, down)}, {s.out, s.out}, 1}, 1, s.act, picks, s.act16, s.act_back);
        launch(c, combine, dim3(m, (h + 255) / 256), 256, 0, stream, s.out, idx, weight, n, k, y, h);
    });
}
