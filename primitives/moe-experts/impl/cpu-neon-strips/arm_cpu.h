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

// Shifts by a number that is known once loops are unrolled; by 0 to 7.
#define SHIFT(n) \
    case n: return vshrq_n_u8(v, n);
INLINE uint8x16_t right(uint8x16_t v, int n) {
    switch (n) { SHIFT(1) SHIFT(2) SHIFT(3) SHIFT(4) SHIFT(5) SHIFT(6) SHIFT(7) }
    return v;
}
#undef SHIFT
#define SHIFT(n) \
    case n: return vshlq_n_u8(v, n);
INLINE uint8x16_t left(uint8x16_t v, int n) {
    switch (n) { SHIFT(1) SHIFT(2) SHIFT(3) SHIFT(4) SHIFT(5) SHIFT(6) SHIFT(7) }
    return v;
}
#undef SHIFT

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
