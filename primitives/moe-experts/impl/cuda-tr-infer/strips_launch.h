// The experts' step cut in two source files, for all kernels in one compile for minutes.
#pragma once
#include <type_traits>

#include "strip_kernels.cuh"

namespace moe_strips {

struct Run {
    moe_tr::Card card;
    cudaStream_t stream;
    Work work;
    dim3 grid;  // strips or tiles of the rows, items, matrices
    Plan plan;
    __host__ dim3 of(int rows) const { return dim3((work.w[0].rows + rows - 1) / rows, grid.y, grid.z); }
};

// Calls f with the code as a type, for the kernels' template.
template <class F>
__host__ void for_code(int code, F f) {
    switch (code) {
        case 2: return f(std::integral_constant<int, 2>());
        case 3: return f(std::integral_constant<int, 3>());
        case 4: return f(std::integral_constant<int, 4>());
        case 5: return f(std::integral_constant<int, 5>());
        case 6: return f(std::integral_constant<int, 6>());
        case 8: return f(std::integral_constant<int, 8>());
        case FP8: return f(std::integral_constant<int, FP8>());
        case FP4: return f(std::integral_constant<int, FP4>());
    }
    throw std::runtime_error("no such code");
}

constexpr int AT_ONCE = 8;  // picks of an item that `few` takes, with a plan

// Items of up to AT_ONCE picks, or without a plan every pick by itself.
void few(const Run& r, int code, const float* x);
// The larger ones.
void tiles(const Run& r, int code, const float* x);
// All, from rounded inputs.
void tiles_f16(const Run& r, int code, const __half* x, const float* back);

}  // namespace moe_strips
