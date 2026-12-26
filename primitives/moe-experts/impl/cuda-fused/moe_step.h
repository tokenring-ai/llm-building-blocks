// The whole mixture-of-experts step on CUDA in three launches: the router's matrix product, the choice of the experts and
// their weights, the experts, the weighted sum, and the shared expert's output on top. Formulas and layouts: ../../SPEC.md, `step`.
// All pointers are device memory. A call queues its kernels on `stream` and returns: 0, or nonzero with the reason in
// moe_step_error(). Nothing is allocated, and nothing is read back.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

extern "C" {

// The matrices of all experts, one behind the other, as the checkpoint has them. `scale` and `global`: NVFP4 only.
struct moe_step_stack {
    const uint8_t* data;
    const uint8_t* scale;  // [n][rows][columns / 16]
    const float* global;   // [n], divides
};

// `type`: 8 Q8_0, 12 Q4_K, 14 Q6_K, 100 NVFP4. h and ffn: multiples of 32, for Q4_K and Q6_K of 256. n: at most 512.
struct moe_step_layer {
    int type, n, h, ffn;
    const float* router;             // [n][h]
    const float* bias;               // [n], added for the choice only; may be null
    struct moe_step_stack gate, up;  // [n][ffn][row bytes of h]
    struct moe_step_stack down;      // [n][h][row bytes of ffn]
    const float* shared_gate;        // [h]: `shared` is multiplied by sigmoid(shared_gate x); null: by 1
};

struct moe_step_choice {
    int k;      // 1 to n
    int score;  // 0 softmax, 1 sigmoid
    int norm;
    float eps, scale;
};

const char* moe_step_error();  // of the last failed call on this thread

// Bytes of the two buffers for up to m tokens, on the current device.
// `scratch` may hold anything. For a batch it is about 5 ffn + 4 h bytes for each pick and 5 h for each token.
// `counters` MUST BE ZERO before its first use. Every call leaves it zero again, so one buffer, large enough for the largest
// m, serves all layers and batches one after another. A call that did not finish (a device error) leaves it unusable.
size_t moe_step_scratch_bytes(const struct moe_step_layer* layer, int k, int m);
size_t moe_step_counter_bytes(int m);

// x [m][h] -> idx [m][k] and weight [m][k], the best expert first, and y [m][h].
// `shared` [m][h]: the shared expert's output for the same x, or null; the last of the three kernels reads it.
// All buffers must be aligned to 16 bytes. If x is not finite, y is NaN; the picks are k different experts even then.
int moe_step(const struct moe_step_layer* layer, const struct moe_step_choice* choice, const float* x, const float* shared, int m,
             int* idx, float* weight, float* y, void* scratch, void* counters, cudaStream_t stream);
}
