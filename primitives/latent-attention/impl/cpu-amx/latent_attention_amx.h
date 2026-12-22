// Multi-head latent attention on one thread with AMX's bfloat16 tiles, to float32 accuracy. No
// allocation. Shapes and formulas: ../../SPEC.md. Any m, n, heads, latent, rope and k.
//
// `cache` says what c and kr hold: 0 float32, 1 float16, 2 bfloat16. Callers split tokens over their
// own threads, or the heads of one token (m = 1 with pointers to some of the heads).
#pragma once
#include <cstddef>
#include <cstdint>

namespace latent_attention_amx {

// Whether this CPU and system have what is needed. Also asks Linux for the use of the tiles, so call it
// once in a process before anything else here.
bool available();

// Floats of `scratch`; its contents do not matter.
size_t scratch_floats(int heads, int latent, int rope);

// ql [m][heads][latent], qr [m][heads][rope], c [n][latent], kr [n][rope]; y [m][heads][latent].
// Token t is position n - m + t and reads the rows up to its own.
void dense(const float* ql, const float* qr, const void* c, const void* kr, int cache, int m, int n, int heads,
           int latent, int rope, float scale, float* y, float* scratch);

// The same, but token t reads the rows idx[t][0 .. k-1], up to the first negative entry.
void indexed(const float* ql, const float* qr, const void* c, const void* kr, int cache, const int32_t* idx, int m, int k,
             int heads, int latent, int rope, float scale, float* y, float* scratch);

}  // namespace latent_attention_amx
