// What the kernel and the code that launches it both have to know.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifndef __host__
#define __host__
#define __device__
#endif

constexpr int R = 2, S = 4, D = 3;  // rows of gate and of up, rows of down, digits

__host__ __device__ constexpr int divide_up(int a, int b) { return (a + b - 1) / b; }
__host__ __device__ constexpr size_t aligned(size_t n) { return (n + 127) & ~size_t(127); }

struct Digits {  // of 32 activations, the lowest digit first
    uint32_t w[D][8];
};

// Where things lie in the scratch memory, in bytes
struct Layout {
    size_t x_scale, f_scale, f, x_digits, f_digits, end;
    __host__ __device__ Layout(int k, int h, int ffn)
        : x_scale(aligned(size_t(2 * k + 2) * 4)),  // before it the counters: waves done of each pick [k], lanes done splitting it [k], x, y
          f_scale(x_scale + aligned(size_t(h) / 32 * 4)),
          f(f_scale + aligned(size_t(k) * (ffn / 32) * 4)),
          x_digits(f + aligned(size_t(k) * ffn * 4)),
          f_digits(x_digits + aligned(size_t(h) / 32 * sizeof(Digits))),
          end(f_digits + aligned(size_t(k) * (ffn / 32) * sizeof(Digits))) {}
};
