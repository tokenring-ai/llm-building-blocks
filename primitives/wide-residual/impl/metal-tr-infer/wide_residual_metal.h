// The wide residual on Metal: the arguments of the kernels in wide_residual.metal and how to dispatch them. Both the kernels and
// the host include this file. All tensors have the types and shapes of ../../SPEC.md.
//
// Function constants:
//   0 uint: hc, 1 to 8
//   1 uint: V, the float4 columns of a row that a thread owns: ceil(h / (4 T)), at most 8, for threadgroups of T threads
//   2 bool: whether h is no multiple of 4
//   3 uint: adds, 0 to 2; 0: the streams are only read
//   4 uint: reads, 1 or 2
//   5 bool: whether there are `rows` (read_rows)
//
// write: wide_write, threads (ceil(h / 4), m).
// read, read_rows, write_read: wide_read, one threadgroup of T threads for each token (each of `rows`). T is a multiple of 32 up to
//   1024 and not more than the pipeline's maxTotalThreadsPerThreadgroup. It takes T / 32 float2 of threadgroup memory at index 0,
//   rounded up to a multiple of 16 bytes.
//
// Buffers: 0 WideShape, 1 streams, 2 y, 3 write, 4 retain, 5 read, 6 norm, 7 x, 8 rows. Those that an operation has not may be unset.
// Few tokens want large threadgroups, many want small ones: more of them wait for memory side by side on a core. The binding
// shows sizes that did well on an M5 Ultra.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct WideShape {
    uint m, h;  // m: rows of x (n of read_rows)
    float eps, max_forget;
};
