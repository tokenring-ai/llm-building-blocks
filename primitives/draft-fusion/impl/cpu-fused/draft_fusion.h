// The input of a multi-token-prediction layer on one thread, AVX-512 and AMX: two RMS norms, two projections and their sum.
// Formulas and byte layouts: ../../SPEC.md.
//
// Weights are read as they lie in the checkpoint, at any alignment: nothing is kept between calls. No allocation; the caller
// brings the scratch memory. For several threads, give each its own rows (from a multiple of 64 on), y + first, gate + first,
// embed's and its own scratch; with `gate`, `shortcut` is embed + first.
#pragma once
#include <cstddef>
#include <cstdint>

namespace draft_fusion {

enum Format { NVFP4, BF16 };
enum Norm { EACH, ALL, MEAN };  // what is normalised: every stream, all of a token's as one vector, their mean

// n rows of k weights. One matrix [n][2 k] for both is two of these: the second starts k columns further on, and both
// have the stride 2 k.
struct Matrix {
    const void* W;         // uint8 [n][stride / 2], or bfloat16 [n][stride]
    const uint8_t* scale;  // NVFP4: [n][stride / 16]
    float global_scale;    // NVFP4: divides
    size_t stride;         // columns from a row to the next
};

struct Args {
    Format format;
    Norm norm;
    int m, streams, n, k;  // k a multiple of 16; at most 64 streams
    float eps;
    Matrix We, Wh;
    const float* enorm;     // [k]
    const float* hnorm;     // [gains][k]
    int gains;              // 1, or one for each stream
    const float* embed;     // [m][k]
    const float* hidden;    // [m][streams][k]
    const float* gate;      // null; or [n], with one stream: y = shortcut + gate * (what it would be otherwise)
    const float* shortcut;  // [m][k], of which the first n of each row are read
};

// Whether this CPU has AVX-512 F, BW, VL and BF16. Also finds out whether it has AMX-BF16 and asks Linux for the
// permission to use it, which it gives to the process: call it once before anything else and before the threads start.
// Without AMX everything works, large batches slower.
bool available();

size_t scratch_bytes(const Args& a);  // 64-byte aligned

// y [m][streams][n], with MEAN [m][n]; `ldy`: floats from one row to the next, at least n.
// Squares of the states are added in float32, so states must stay below 1e17 or so.
void fuse(const Args& a, float* y, size_t ldy, void* scratch);

}  // namespace draft_fusion
