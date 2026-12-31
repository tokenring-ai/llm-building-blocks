// Starts kernels on an AMD GPU without HIP or any other library of ROCm: memory and a queue from the Linux kernel driver
// (/dev/kfd), and the GPU's own command packets (PM4), written by hand. A small launch that sees all that the launch before it
// wrote takes a third of the time of HIP's; it drops only the caches that can be stale.
//
// It works beside ROCm in one process, and on memory that HIP allocated, but HIP has to be there first: call hipInit(0) before the
// first Gpu. A process gets one address space on the GPU, and ROCm cannot join one that it did not make.
//
// GPUs: integrated ones with gfx11 (RDNA3 and 3.5). Kernels: 32-lane waves, one dimension, only the pointer to their arguments
// in registers, no scratch memory and no LDS. Everything else is refused. Not for use from two threads at once.
//
// DANGER: kernels that wait for each other for ever (or one that never ends) hang the GPU, and the Linux driver then resets it,
// for every program that uses it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace amd_direct {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
struct NoGpu : Error { using Error::Error; };  // this machine has none that this can drive

struct Kernel {
    uint64_t code = 0;  // address of its first instruction
    uint32_t rsrc1 = 0, rsrc2 = 0, rsrc3 = 0, argument_bytes = 0;
};

// What a launch waits for.
enum class After {
    nothing,  // may run together with the launches before it, and sees nothing they write
    all,      // starts when they have ended, and sees what they wrote
};

class Gpu {
public:
    explicit Gpu(int index);  // among the GPUs that /sys/class/kfd lists
    ~Gpu();                   // stops the queue, whatever still runs, and frees all its memory
    Gpu(const Gpu&) = delete;

    int gfx() const;           // 110501 for gfx1151
    uint32_t location() const;  // PCI bus << 8 | device << 3 | function

    // Memory of the GPU, which the CPU can write fast and read slowly. The CPU may touch it only while nothing runs.
    void* alloc(size_t bytes);
    void free(void* p);  // nothing may use it any more

    // A kernel from a code object, as `clang++ --target=amdgcn-amd-amdhsa -mcpu=gfx1151 -nogpulib` writes it. Loads the whole
    // object; it stays until the Gpu goes.
    Kernel load(const void* code_object, size_t bytes, const char* name);

    // Queues `groups` workgroups of `lanes` lanes and returns. The arguments are copied.
    void launch(const Kernel& k, const void* arguments, size_t bytes, uint32_t groups, uint32_t lanes, After after);
    template <class T> void launch(const Kernel& k, const T& arguments, uint32_t groups, uint32_t lanes, After after) {
        launch(k, &arguments, sizeof arguments, groups, lanes, after);
    }
    // Until all has ended and the CPU can see it. Throws after `seconds`: the GPU hangs, and this object is lost.
    void wait(double seconds = 10);

private:
    struct State;
    std::unique_ptr<State> s;
};

}  // namespace amd_direct
