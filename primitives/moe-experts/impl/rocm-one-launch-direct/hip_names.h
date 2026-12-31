// The few names of HIP that the kernel uses, from the compiler's own builtins. There is no device library behind it.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifndef __host__
#define __host__
#define __device__
#endif
#define __forceinline__ inline __attribute__((always_inline))
#define __global__ static inline __attribute__((always_inline))
#define __launch_bounds__(n)
struct Id { int x; };
#define threadIdx (Id{int(__builtin_amdgcn_workitem_id_x())})
#define blockIdx (Id{int(__builtin_amdgcn_workgroup_id_x())})
#define __HIP_MEMORY_SCOPE_AGENT __MEMORY_SCOPE_DEVICE
#define __hip_atomic_fetch_add __scoped_atomic_fetch_add
#define __hip_atomic_load __scoped_atomic_load_n
#define __hip_atomic_store __scoped_atomic_store_n
#define NAN __builtin_nanf("")
template <class T> __forceinline__ T min(T a, T b) { return a < b ? a : b; }
__forceinline__ float expf(float x) { return __builtin_elementwise_exp(x); }
__forceinline__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__forceinline__ float fabsf(float a) { return __builtin_fabsf(a); }
