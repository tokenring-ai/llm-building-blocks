// What this Arm CPU has beyond plain NEON, and how a function asks the compiler for it.
#pragma once
#include <arm_neon.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <sys/auxv.h>
#endif

#define DOTPROD __attribute__((target("+dotprod")))
#define I8MM __attribute__((target("+dotprod+i8mm")))
#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

namespace arm_cpu {

#if defined(__APPLE__)
inline bool has(const char* name) {
    int v = 0;
    size_t size = sizeof v;
    return sysctlbyname(name, &v, &size, nullptr, 0) == 0 && v;
}
inline bool dotprod() { return has("hw.optional.arm.FEAT_DotProd"); }
inline bool i8mm() { return has("hw.optional.arm.FEAT_I8MM"); }
#else
inline bool dotprod() { return getauxval(AT_HWCAP) >> 20 & 1; }  // HWCAP_ASIMDDP
inline bool i8mm() { return getauxval(AT_HWCAP2) >> 13 & 1; }    // HWCAP2_I8MM
#endif

}  // namespace arm_cpu
