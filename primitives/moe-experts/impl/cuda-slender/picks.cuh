// From this repository's moe-experts/cuda-tr-infer (MIT, copyright Mark Dierolf): the plan of a batch, and the sum over a token's picks. Here with 128 picks at most in a tile.
#pragma once
#include "launch.cuh"

namespace moe_tr {

constexpr int MAX_EXPERTS = 512;
constexpr int ITEM = 128;  // picks, at most

struct Item {
    int expert, first, count;
};

// One block of 512 threads: each warp counts and places a sixteenth of the picks, thread e cuts up those of expert e. An
// expert's picks keep their order, so which of them share an item, and with that every bit of the result, is always the same.
static __global__ void __launch_bounds__(512) make_plan(const int* __restrict__ idx, int picks, int n, int* __restrict__ sorted,
                                                 Item* __restrict__ items, int* __restrict__ total) {
    WAIT_FOR_PREVIOUS();
    constexpr int WARPS = 16;
    __shared__ int next[WARPS][512], rows[512], tiles[512];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int part = (picks + 512 - 1) / 512 * 32, from = min(warp * part, picks), to = min(from + part, picks);
#pragma unroll
    for (int w = 0; w < WARPS; ++w) next[w][e] = 0;
    __syncthreads();
    // For 32 picks: which lanes have the same expert as this one; 0 for a pick that is none.
    const auto alike = [&](int p, int& expert) {
        expert = p < to && in_pool(idx[p], n) ? idx[p] : -1;
        const uint32_t same = __match_any_sync(0xffffffffu, expert);
        return expert < 0 ? 0u : same;
    };
    for (int p = from + lane; p - lane < to; p += 32) {
        int expert;
        const uint32_t same = alike(p, expert);
        if (same >> lane == 1) next[warp][expert] += __popc(same);  // the last of them, for all
    }
    __syncthreads();
    int c = 0;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        const int here = next[w][e];
        next[w][e] = c, c += here;
    }
    const int mine = (c + ITEM - 1) / ITEM;
    rows[e] = c, tiles[e] = mine;
    __syncthreads();
    for (int d = 1; d < 512; d <<= 1) {
        const int a = e >= d ? rows[e - d] : 0, b = e >= d ? tiles[e - d] : 0;
        __syncthreads();
        rows[e] += a, tiles[e] += b;
        __syncthreads();
    }
    const int start = rows[e] - c, first_tile = tiles[e] - mine;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) next[w][e] += start;
    __syncthreads();
    for (int p = from + lane; p - lane < to; p += 32) {
        int expert;
        const uint32_t same = alike(p, expert);
        const int at = same ? next[warp][expert] : 0;
        __syncwarp();
        if (same) sorted[at + __popc(same & ((1u << lane) - 1))] = p;
        if (same >> lane == 1) next[warp][expert] = at + __popc(same);
        __syncwarp();
    }
    for (int i = 0; i < mine; ++i) items[first_tile + i] = Item{e, start + i * ITEM, min(ITEM, c - i * ITEM)};
    if (e == 511) *total = tiles[511];
}

// y[t] = sum over j of weight * out, the picks in their order. grid (tokens, h / 256), 256 threads.
static __global__ void combine(const float* __restrict__ out, const int* __restrict__ idx, const float* __restrict__ weight, int n, int k,
                        float* __restrict__ y, int h) {
    WAIT_FOR_PREVIOUS();
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= h) return;
    const size_t first = size_t(blockIdx.x) * k;
    float sum = 0.f;
    for (int j = 0; j < k; ++j)
        if (in_pool(idx[first + j], n)) sum = fmaf(weight[first + j], out[(first + j) * h + col], sum);
    y[size_t(blockIdx.x) * h + col] = sum;
}

}  // namespace moe_tr
