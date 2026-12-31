// The kernel of the chain, for clang alone: no HIP, no device library.
#include <stdint.h>

extern "C" __attribute__((amdgpu_kernel, visibility("protected"), amdgpu_flat_work_group_size(32, 32)))
void chain_step(const uint32_t* from, uint32_t* to, uint32_t n) {
    const uint32_t i = __builtin_amdgcn_workgroup_id_x() * 32 + __builtin_amdgcn_workitem_id_x();
    to[i] = from[(uint64_t(i) * 97 + 32) % n] + 1;
}
