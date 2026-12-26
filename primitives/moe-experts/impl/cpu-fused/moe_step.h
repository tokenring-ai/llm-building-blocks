// The whole mixture-of-experts step on one thread, AVX-512: the router's matrix product, the choice of the experts and their
// weights, the experts, the weighted sum, and the shared expert's output on top. Formulas and layouts: ../../SPEC.md, `step`.
//
// All tensors are read as they lie in the checkpoint, at any alignment: nothing is repacked or kept between calls. No
// allocation, no global state; the caller brings the scratch memory.
//
// For several threads, share out the experts: `route` once, then for every thread `experts` with the whole batch, the picks of the
// others' experts set to -1, its own scratch and its own y, all but one of them starting from zeros; and add up the ys.
#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_step {

enum Type { Q8_0 = 8, Q4_K = 12, Q6_K = 14, NVFP4 = 100 };  // ggml's numbers, and 100
enum Score { SOFTMAX = 0, SIGMOID = 1 };

// The matrices of all experts, one behind the other. `scale` [n][rows][columns / 16] and `global` [n], which divides: NVFP4 only.
struct Stack {
    const uint8_t* data;
    const uint8_t* scale;
    const float* global;
};

// h and ffn: multiples of 32, for Q4_K and Q6_K of 256.
struct Layer {
    Type type;
    int n, h, ffn;
    const float* router;       // [n][h]
    const float* bias;         // [n], added for the choice only; may be null
    Stack gate, up;            // [n][ffn][row bytes of h]
    Stack down;                // [n][h][row bytes of ffn]
    const float* shared_gate;  // [h]: `shared` is multiplied by sigmoid(shared_gate x); null: by 1
};
struct Choice {
    int k;  // 1 to n
    Score score;
    bool norm;
    float eps, scale;
};

bool available();  // this CPU has AVX-512F, BW, DQ and VL

// Bytes of `scratch`, 64-byte aligned, for any of the calls below.
size_t scratch_bytes(const Layer& l, int k, int m);

// x [m][h] -> idx [m][k] and weight [m][k], the best expert first, and y [m][h]. `shared` [m][h], the shared expert's output for the same x,
// may be null.
void step(const Layer& l, const Choice& c, const float* x, const float* shared, int m, int32_t* idx, float* weight, float* y, void* scratch);

// Its two halves. `route` also writes to y what the experts are added to: the shared expert's share, or zeros.
void route(const Layer& l, const Choice& c, const float* x, const float* shared, int m, int32_t* idx, float* weight, float* y, void* scratch);
void experts(const Layer& l, int k, const float* x, int m, const int32_t* idx, const float* weight, float* y, void* scratch);

}  // namespace moe_step
