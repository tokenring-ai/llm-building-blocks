// Per-layer embeddings on Metal: the arguments of the kernels in per_layer_embedding.metal and how to dispatch them. Both the kernels
// and the host include this file. All tensors have the types and shapes of ../../SPEC.md.
//
// Function constants:
//   0 uint: V, the float4 of a row that a thread has: ceil(h / (4 T)), at most 8, for threadgroups of T threads
//   1 bool: whether the width of a row is no multiple of 4
//   2 bool: whether there is an old row
//
// inputs, add: ple_rows, a threadgroup of T threads (a multiple of 32) for each row: threadgroups (rows of a token, tokens). For
//   threadgroup memory 0: T / 32 floats, rounded up to 16 bytes. The buffers `result` and `old` may be the same, or `result` and `y`.
// gate: ple_gate, threads (ceil(dim / 4), m). `result` and `a` may be the same.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct PleRows {  // result = old * keep + y / sqrt(mean(y^2) * square + eps) * norm * by
    uint h;
    float keep, square, eps, by;
};
struct PleGate {
    uint dim, first, apart;  // where the layer's inputs begin, and from one token's to the next one's
};
