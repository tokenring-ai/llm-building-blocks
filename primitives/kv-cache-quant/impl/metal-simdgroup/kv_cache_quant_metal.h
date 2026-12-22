// The rotated, block-quantized key/value cache on Metal: the arguments of the kernels in
// kv_cache_quant.metal and how to dispatch them. Both the kernels and the host include this file.
//
// Tensors are contiguous, in the shapes of ../../SPEC.md; no scratch memory. A unit is 128 values, or as
// many as are rotated together if those are more, up to 4096. The kernels are kv_<operation>_<unit / 128>;
// dispatchThreads(32 * ceil(m * n / unit)) in threadgroups of 128. Function constants: 0 uint = log2 of
// the length that is rotated (n for hadamard, 1 to 12; rot for the others, 5 to 12, or 0 for none); 1 uint
// = bits (8 or 4; not read by hadamard).
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
typedef uint32_t uint;
#endif

struct KvCacheArgs {
    uint values;  // m * n
};
