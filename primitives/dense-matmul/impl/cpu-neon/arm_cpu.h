// What this Arm CPU has beyond plain NEON, and how a function asks the compiler for it.
#pragma once
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#endif

#define MATRIX __attribute__((target("+bf16")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace arm_cpu {

#if defined(__APPLE__)
inline bool bf16() {
    int v = 0;
    size_t size = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_BF16", &v, &size, nullptr, 0) == 0 && v;
}
#else
inline bool bf16() { return getauxval(AT_HWCAP2) >> 14 & 1; }  // HWCAP2_BF16
#endif

}  // namespace arm_cpu
