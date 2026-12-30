// A LoRA adapter beside one matrix on Metal: the arguments of the kernels in lora_add.metal and how to dispatch them. Both the kernels
// and the host include this file. Formulas and layouts: ../../SPEC.md (`add`).
//
// The kernels read the adapter's bytes as they are. y may be y0. An r that is a multiple of 4 is faster.
// Function constant 0 (int): the adapter's type, 0 float32, 1 float16, 30 bfloat16. Bind
//     0 LoArgs, 1 a, 2 b, 3 scale, 4 x, 5 y0, 6 y, 7 scratch: float [m][(r + 3) / 4 * 4]
//   1. lo_low_1 or lo_low_4 (faster from m * r = LO_BATCH on), threadgroups (ceil(r / 4), ceil(m / 1 or 4)) of 256 threads
//   2. a barrier, then lo_high_1 or, for more than one token, lo_high_8, threadgroups (ceil(n / 256), ceil(m / 1 or 8)) of 256 threads
#pragma once

#define LO_BATCH 2048

struct LoArgs {
    int n, k, m, r;  // k: a multiple of 8
};
