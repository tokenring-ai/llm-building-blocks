#include "moe_experts_direct.h"
#include "moe_experts_layout.h"

size_t moe_experts_direct_scratch_bytes(int k, int h, int ffn) { return Layout(k, h, ffn).end; }
size_t moe_experts_direct_counter_bytes(int k) { return size_t(2 * k + 2) * 4; }

void moe_experts_direct(amd_direct::Gpu& gpu, const amd_direct::Kernel& kernel, const uint8_t* gate, const uint8_t* up, const uint8_t* down,
                        int n, int h, int ffn, const int* idx, const float* weight, int k, const float* x, float* y, void* scratch) {
    if (n < 1 || k < 1 || h < 32 || ffn < 32 || h % 32 || ffn % 32) throw amd_direct::Error("n and k must be positive, h and ffn multiples of 32");
    const size_t waves = size_t(divide_up(h, 1024)) + size_t(divide_up(ffn, R)) * k + divide_up(h, S);
    if (waves >= size_t(1) << 26) throw amd_direct::Error("too many workgroups for one launch");
    struct Arguments {  // as the kernel's, in order
        const void *gate, *up, *down;
        int n, h, ffn, pad;
        const void *idx, *weight;
        int k, pad2;
        const void* x;
        void *scratch, *y;
    };
    static_assert(sizeof(Arguments) == 88, "the kernel's arguments");
    gpu.launch(kernel, Arguments{gate, up, down, n, h, ffn, 0, idx, weight, k, 0, x, scratch, y}, uint32_t(waves), 32, amd_direct::After::all);
}
