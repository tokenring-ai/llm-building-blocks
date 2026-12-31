// See amd_direct.h. The steps to a queue, the size of what the driver wants for it and the packets follow tinygrad's
// runtime/ops_amd.py (MIT, the tiny corp; see LICENSE).
#include "amd_direct.h"

#include <drm/amdgpu_drm.h>
#include <elf.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <map>
#include <mutex>
#include <vector>

namespace amd_direct {
namespace {

constexpr size_t PAGE = 4096;
constexpr uint32_t RING = 1 << 18, ARGUMENTS = 1 << 20;  // 32-bit words, bytes; both powers of two
// The CPU writes the arguments of a launch while others run, past L2. So no two launches share a line of L2, which could be read too
// early, and L2 is dropped each time the arguments start again at the front.
constexpr size_t LINE = 128;
constexpr uint32_t LARGEST = 256;                        // words that one launch may take, and more than it does

[[noreturn]] void fail(const std::string& what) { throw Error(what + ": " + std::strerror(errno)); }

struct File {
    int fd = -1;
    ~File() { if (fd >= 0) close(fd); }
};

int control(int fd, unsigned long op, void* arg) {
    int r;
    do r = ioctl(fd, op, arg);
    while (r < 0 && (errno == EINTR || errno == EAGAIN));
    return r;
}

struct Node {
    uint32_t gpu;
    std::map<std::string, uint64_t> has;
};

Node find_node(int index) {
    for (int i = 0, seen = 0;; ++i) {
        const std::string dir = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(i);
        std::unique_ptr<FILE, int (*)(FILE*)> id(std::fopen((dir + "/gpu_id").c_str(), "r"), std::fclose);
        if (!id) throw NoGpu("no AMD GPU " + std::to_string(index));
        Node n{};
        if (std::fscanf(id.get(), "%u", &n.gpu) != 1 || !n.gpu || seen++ != index) continue;
        std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen((dir + "/properties").c_str(), "r"), std::fclose);
        char name[128];
        unsigned long value;
        while (f && std::fscanf(f.get(), "%127s %lu", name, &value) == 2) n.has[name] = value;
        return n;
    }
}

// The process's address space on a GPU belongs to the first file through which anything in the process asked for it, and lasts as long as
// the process. So the two files stay open, and if ROCm was first, its file is the one to use.
struct Space {
    int kfd, drm;
};
Space space(const Node& n) {
    static std::mutex mutex;
    static std::map<uint32_t, Space> all;
    const std::lock_guard<std::mutex> lock(mutex);
    if (const auto at = all.find(n.gpu); at != all.end()) return at->second;
    const auto minor = n.has.find("drm_render_minor");
    if (minor == n.has.end()) throw NoGpu("the GPU has no render node");
    const std::string path = "/dev/dri/renderD" + std::to_string(minor->second);
    File kfd{open("/dev/kfd", O_RDWR | O_CLOEXEC)}, drm{open(path.c_str(), O_RDWR | O_CLOEXEC)};
    if (kfd.fd < 0 || drm.fd < 0) throw NoGpu("cannot open /dev/kfd and " + path + ": " + std::strerror(errno));

    drm_amdgpu_info_device d{};
    drm_amdgpu_info q{};
    q.return_pointer = reinterpret_cast<uint64_t>(&d), q.return_size = sizeof d, q.query = AMDGPU_INFO_DEV_INFO;
    if (control(drm.fd, DRM_IOCTL_AMDGPU_INFO, &q) < 0) fail("ask what the GPU is");
    if (!(d.ids_flags & AMDGPU_IDS_FLAGS_FUSION)) throw NoGpu("not an integrated GPU: the CPU's writes would need another flush");

    kfd_ioctl_acquire_vm_args a{uint32_t(drm.fd), n.gpu};
    Space found{kfd.fd, -1};
    if (control(kfd.fd, AMDKFD_IOC_ACQUIRE_VM, &a) == 0) {
        found.drm = drm.fd;
        drm.fd = -1;
    } else if (errno == EBUSY) {
        struct stat want, is;
        if (fstat(drm.fd, &want)) fail("fstat");
        for (int fd = 0, end = int(sysconf(_SC_OPEN_MAX)); fd < std::min(end, 65536) && found.drm < 0; ++fd) {
            if (fd == drm.fd || fstat(fd, &is) || !S_ISCHR(is.st_mode) || is.st_rdev != want.st_rdev) continue;
            a.drm_fd = uint32_t(fd);
            if (control(kfd.fd, AMDKFD_IOC_ACQUIRE_VM, &a) == 0) found.drm = fd;
        }
        if (found.drm < 0) throw Error("this process already uses the GPU, through a file that is not open any more");
    } else {
        fail("get an address space on the GPU");
    }
    kfd.fd = -1;
    return all[n.gpu] = found;
}

// ---- PM4 packets of gfx11 ----

constexpr uint32_t low(uint64_t v) { return uint32_t(v); }
constexpr uint32_t high(uint64_t v) { return uint32_t(v >> 32); }

struct Packets {
    uint32_t w[LARGEST];
    uint32_t n = 0;

    void add(uint32_t v) { w[n++] = v; }
    void packet(uint32_t op, std::initializer_list<uint32_t> v) {
        add(3u << 30 | uint32_t(v.size() - 1) << 16 | op << 8);
        for (uint32_t x : v) add(x);
    }
    // Compute registers from `at` on (number - 0x2c00)
    void set(uint32_t at, std::initializer_list<uint32_t> v) {
        add(3u << 30 | uint32_t(v.size()) << 16 | 0x76u << 8);
        add(at);
        for (uint32_t x : v) add(x);
    }
    void wait_for_waves() { packet(0x46, {7u | 4u << 8}); }  // CS_PARTIAL_FLUSH
    // Drops the scalar caches, L0 and L1. L2 is one for the whole GPU and has what waves wrote. `host`: the CPU may have written
    // too, also code, so L2 and the instruction caches go as well.
    void drop_caches(bool host) {
        const uint32_t metadata_scalar = 0xfu << 4, l0_l1 = 3u << 8, l2 = 3u << 14, code = 1;
        packet(0x58, {0, ~0u, ~0u, 0, 0, 0, metadata_scalar | l0_l1 | (host ? l2 | code : 0)});
    }
    void kernel(const Kernel& k, uint32_t lanes) {
        set(0x20c, {low(k.code >> 8), high(k.code >> 8)});
        set(0x212, {k.rsrc1, k.rsrc2});
        set(0x228, {k.rsrc3});
        set(0x21b, {0, 0, 0});  // no restart
        set(0x215, {0});        // no limit on waves
        set(0x204, {0, 0, 0, lanes, 1, 1, 0, 0});
    }
    void dispatch(uint64_t arguments, uint32_t groups) {
        set(0x240, {low(arguments), high(arguments)});
        packet(0x15, {groups, 1, 1, 1u | 1u << 2 | 1u << 15});  // on, count from 0, 32 lanes
    }
    // Once all waves have ended, writes `v`. `host`: writes L2 back first, for the CPU.
    void signal(volatile uint32_t* at, uint32_t v, bool host) {
        const uint64_t a = reinterpret_cast<uint64_t>(at);
        packet(0x49, {0x14u | 5u << 8 | (host ? 0xfu << 12 | 7u << 20 : 0u), 1u << 29, low(a), high(a), v, 0, 0});
    }
};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

struct Gpu::State {
    struct Memory {
        uint64_t handle;
        size_t bytes;
    };
    struct Mark {  // once the GPU has written `signal`, the ring and the arguments are free up to here
        uint32_t signal;
        uint64_t words, arguments;
    };

    Node node;
    Space files;
    std::map<void*, Memory> memory;
    std::vector<std::pair<std::vector<char>, char*>> objects;
    uint32_t* ring = nullptr;
    char* arguments = nullptr;
    volatile uint64_t *write = nullptr, *bell = nullptr;
    void* bells = nullptr;
    volatile uint32_t* done = nullptr;  // the last signal
    uint32_t queue = 0, signals = 0;
    bool open = false, lost = false, idle = true;  // idle: nothing queued since the last wait, so the CPU may have written
    uint64_t words = 0, words_free = RING, bytes = 0, bytes_free = ARGUMENTS;
    std::deque<Mark> marks;
    Kernel last;
    uint32_t last_lanes = 0;

    void* alloc(size_t n, bool host) {
        n = (std::max<size_t>(n, 1) + PAGE - 1) & ~(PAGE - 1);
        void* p = mmap(nullptr, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) fail("reserve addresses");
        kfd_ioctl_alloc_memory_of_gpu_args a{};
        a.va_addr = reinterpret_cast<uint64_t>(p), a.size = n, a.gpu_id = node.gpu;
        a.flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                  KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        a.flags |= host ? KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
                        : KFD_IOC_ALLOC_MEM_FLAGS_VRAM;
        if (control(files.kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) < 0) {
            const int e = errno;
            munmap(p, n);
            errno = e;
            fail("allocate " + std::to_string(n) + " bytes on the GPU");
        }
        memory[p] = {a.handle, n};
        kfd_ioctl_map_memory_to_gpu_args m{};
        m.handle = a.handle, m.device_ids_array_ptr = reinterpret_cast<uint64_t>(&node.gpu), m.n_devices = 1;
        if (mmap(p, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, files.drm, off_t(a.mmap_offset)) != p ||
            control(files.kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) < 0 || m.n_success != 1) {
            const int e = errno;
            free(p);
            errno = e;
            fail("map memory");
        }
        return p;
    }

    void free(void* p) {
        const auto at = memory.find(p);
        if (at == memory.end()) throw Error("free: not from alloc");
        kfd_ioctl_unmap_memory_from_gpu_args u{};
        u.handle = at->second.handle, u.device_ids_array_ptr = reinterpret_cast<uint64_t>(&node.gpu), u.n_devices = 1;
        (void)control(files.kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
        munmap(p, at->second.bytes);
        kfd_ioctl_free_memory_of_gpu_args f{at->second.handle};
        (void)control(files.kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f);
        memory.erase(at);
    }

    void make_queue() {
        const auto has = [&](const char* name) {
            const auto at = node.has.find(name);
            if (at == node.has.end() || !at->second) throw NoGpu(std::string("the driver does not say ") + name);
            return at->second;
        };
        ring = static_cast<uint32_t*>(alloc(RING * 4, true));
        arguments = static_cast<char*>(alloc(ARGUMENTS, false));
        char* page = static_cast<char*>(alloc(PAGE, true));
        std::memset(page, 0, PAGE);
        write = reinterpret_cast<uint64_t*>(page + 64);
        done = reinterpret_cast<uint32_t*>(page + 1024);
        const size_t save = has("cwsr_size"), debug = (has("simd_count") * has("max_waves_per_simd") * 32 + 63) & ~size_t(63);
        kfd_ioctl_create_queue_args a{};
        a.ring_base_address = reinterpret_cast<uint64_t>(ring), a.ring_size = RING * 4;
        a.write_pointer_address = reinterpret_cast<uint64_t>(write), a.read_pointer_address = reinterpret_cast<uint64_t>(page + 128);
        a.gpu_id = node.gpu, a.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE, a.queue_percentage = 100, a.queue_priority = 7;
        a.eop_buffer_address = reinterpret_cast<uint64_t>(alloc(PAGE, false)), a.eop_buffer_size = PAGE;
        a.ctx_save_restore_address = reinterpret_cast<uint64_t>(alloc(save + debug, false));  // where the driver puts waves it stops
        a.ctx_save_restore_size = uint32_t(save), a.ctl_stack_size = uint32_t(has("ctl_stack_size"));
        if (control(files.kfd, AMDKFD_IOC_CREATE_QUEUE, &a) < 0) fail("make a queue");
        queue = a.queue_id, open = true;
        const uint64_t base = a.doorbell_offset & ~uint64_t(2 * PAGE - 1);
        bells = mmap(nullptr, 2 * PAGE, PROT_READ | PROT_WRITE, MAP_SHARED, files.kfd, off_t(base));
        if (bells == MAP_FAILED) bells = nullptr, fail("map the doorbell");
        bell = reinterpret_cast<uint64_t*>(static_cast<char*>(bells) + (a.doorbell_offset - base));
    }

    ~State() {
        if (open) {
            kfd_ioctl_destroy_queue_args d{queue, 0};
            (void)control(files.kfd, AMDKFD_IOC_DESTROY_QUEUE, &d);
        }
        if (bells) munmap(bells, 2 * PAGE);
        while (!memory.empty()) free(memory.begin()->first);
    }

    void until(uint32_t signal, double seconds) {
        const double end = now() + seconds;
        for (unsigned i = 0; int32_t(*done - signal) < 0; ++i) {
            __builtin_ia32_pause();
            if (i % 1024 == 1023 && now() > end) {
                lost = true;
                throw Error("no answer from the GPU in time: it hangs, or a kernel does not end");
            }
        }
        while (!marks.empty() && int32_t(*done - marks.front().signal) >= 0) {
            words_free = marks.front().words + RING, bytes_free = marks.front().arguments + ARGUMENTS;
            marks.pop_front();
        }
    }

    void put(const Packets& p) {
        for (uint32_t i = 0; i < p.n; ++i) ring[words++ % RING] = p.w[i];
    }
    void submit() {
        __builtin_ia32_sfence();  // arguments and packets first
        *write = words;
        __builtin_ia32_sfence();
        *bell = words;
    }
    uint32_t mark(bool host) {
        Packets p;
        p.signal(done, ++signals, host);
        put(p);
        marks.push_back({signals, words, bytes});
        return signals;
    }
    // Room for a launch: a mark each eighth of the ring, and a wait for the oldest if it is full.
    void room(size_t argument_bytes) {
        const uint64_t w = marks.empty() ? words_free - RING : marks.back().words, b = marks.empty() ? bytes_free - ARGUMENTS : marks.back().arguments;
        if (words - w > RING / 8 || bytes - b > ARGUMENTS / 8) mark(false);
        while (words + 2 * LARGEST > words_free || bytes + argument_bytes > bytes_free) until(marks.front().signal, 10);
    }
    void usable() const {
        if (lost) throw Error("the GPU did not answer before: this queue is lost");
    }
};

Gpu::Gpu(int index) : s(new State) {
    s->node = find_node(index);
    if (gfx() / 10000 != 11) throw NoGpu("not a gfx11 GPU but " + std::to_string(gfx()));
    s->files = space(s->node);
    s->make_queue();
}
Gpu::~Gpu() = default;

int Gpu::gfx() const { return int(s->node.has["gfx_target_version"]); }
uint32_t Gpu::location() const { return uint32_t(s->node.has["location_id"]); }
void* Gpu::alloc(size_t bytes) { return s->alloc(bytes, false); }
void Gpu::free(void* p) { s->free(p); }

Kernel Gpu::load(const void* code_object, size_t bytes, const char* name) {
    const char* file = static_cast<const char*>(code_object);
    const auto part = [&](uint64_t at, uint64_t n) {
        if (at > bytes || n > bytes - at) throw Error("the code object is cut short");
        return file + at;
    };
    const auto* e = reinterpret_cast<const Elf64_Ehdr*>(part(0, sizeof(Elf64_Ehdr)));
    if (std::memcmp(e->e_ident, ELFMAG, SELFMAG) || e->e_machine != 224) throw Error("not a code object of an AMD GPU");
    // the processor in the code object's flags, for those of gfx11
    static const std::map<int, uint32_t> processors = {{110000, 0x41}, {110001, 0x46}, {110002, 0x47}, {110003, 0x44},
                                                      {110500, 0x43}, {110501, 0x4a}, {110502, 0x55}, {110503, 0x58}};
    const auto mine = processors.find(gfx());
    if (mine == processors.end() || (e->e_flags & 0xff) != mine->second) throw Error("the code object is for another GPU");
    const auto* ph = reinterpret_cast<const Elf64_Phdr*>(part(e->e_phoff, uint64_t(e->e_phnum) * sizeof(Elf64_Phdr)));
    const auto* sh = reinterpret_cast<const Elf64_Shdr*>(part(e->e_shoff, uint64_t(e->e_shnum) * sizeof(Elf64_Shdr)));

    char* base = nullptr;
    for (const auto& o : s->objects)
        if (o.first.size() == bytes && !std::memcmp(o.first.data(), file, bytes)) base = o.second;
    if (!base) {
        s->usable();
        if (!s->idle) throw Error("load: wait first");
        size_t span = 0;
        for (int i = 0; i < e->e_phnum; ++i)
            if (ph[i].p_type == PT_LOAD) span = std::max<size_t>(span, ph[i].p_vaddr + ph[i].p_memsz);
        for (int i = 0; i < e->e_shnum; ++i)
            if ((sh[i].sh_type == SHT_RELA || sh[i].sh_type == SHT_REL) && sh[i].sh_size) throw Error("the code object has relocations");
        base = static_cast<char*>(s->alloc(span + PAGE, false));  // the GPU fetches instructions ahead
        std::memset(base, 0, span + PAGE);
        for (int i = 0; i < e->e_phnum; ++i)
            if (ph[i].p_type == PT_LOAD) std::memcpy(base + ph[i].p_vaddr, part(ph[i].p_offset, ph[i].p_filesz), ph[i].p_filesz);
        s->objects.emplace_back(std::vector<char>(file, file + bytes), base);
    }

    struct Descriptor {  // llvm: amdhsa kernel descriptor
        uint32_t lds, scratch, arguments, reserved0;
        int64_t entry;
        uint32_t reserved1[5], rsrc3, rsrc1, rsrc2;
        uint16_t properties, preload;
        uint32_t reserved2;
    };
    static_assert(sizeof(Descriptor) == 64, "64 bytes");
    const std::string want = std::string(name) + ".kd";
    for (int i = 0; i < e->e_shnum; ++i) {
        if (sh[i].sh_type != SHT_DYNSYM || sh[i].sh_link >= e->e_shnum) continue;
        const auto& text = sh[sh[i].sh_link];
        const char* names = part(text.sh_offset, text.sh_size);
        const auto* symbols = reinterpret_cast<const Elf64_Sym*>(part(sh[i].sh_offset, sh[i].sh_size));
        for (size_t j = 0; j < sh[i].sh_size / sizeof(Elf64_Sym); ++j) {
            const auto& y = symbols[j];
            if (y.st_name >= text.sh_size || want.size() + 1 > text.sh_size - y.st_name || std::strcmp(names + y.st_name, want.c_str())) continue;
            Descriptor d;
            bool there = false;
            for (int k = 0; k < e->e_phnum; ++k)
                if (ph[k].p_type == PT_LOAD && y.st_value >= ph[k].p_vaddr && y.st_value + sizeof d <= ph[k].p_vaddr + ph[k].p_filesz)
                    std::memcpy(&d, part(y.st_value - ph[k].p_vaddr + ph[k].p_offset, sizeof d), sizeof d), there = true;
            if (!there) throw Error(want + " is not in the code object's memory");
            constexpr uint32_t ARGUMENT_POINTER = 1 << 3, WAVES_OF_32 = 1 << 10;
            if (d.lds || d.scratch) throw Error(std::string(name) + " needs LDS or scratch memory");
            if (!(d.properties & WAVES_OF_32)) throw Error(std::string(name) + " has waves of 64 lanes");
            if ((d.properties & 0x7f & ~ARGUMENT_POINTER) || d.preload || (d.rsrc2 >> 1 & 31) != (d.properties & ARGUMENT_POINTER ? 2u : 0u))
                throw Error(std::string(name) + " wants more in its registers than the pointer to its arguments");
            // PRIV, without which the driver could not stop and save its waves
            return {reinterpret_cast<uint64_t>(base) + y.st_value + uint64_t(d.entry), d.rsrc1 | 1u << 20, d.rsrc2, d.rsrc3, d.arguments};
        }
    }
    throw Error(std::string("no kernel ") + name + " in the code object");
}

void Gpu::launch(const Kernel& k, const void* from, size_t bytes, uint32_t groups, uint32_t lanes, After after) {
    s->usable();
    if (!k.code || !groups || !lanes || lanes > 1024) throw Error("launch: no kernel, no groups, or more than 1024 lanes");
    if (bytes != k.argument_bytes) throw Error("launch: the kernel takes " + std::to_string(k.argument_bytes) + " bytes of arguments, not " + std::to_string(bytes));
    const size_t size = std::max((bytes + LINE - 1) & ~(LINE - 1), LINE);
    if (size > ARGUMENTS / 8) throw Error("launch: too many arguments");
    if (s->bytes % ARGUMENTS + size > ARGUMENTS) s->bytes += ARGUMENTS - s->bytes % ARGUMENTS;  // in one piece
    const bool again = s->bytes && s->bytes % ARGUMENTS == 0;
    s->room(size);
    char* to = s->arguments + s->bytes % ARGUMENTS;
    if (bytes) std::memcpy(to, from, bytes);
    s->bytes += size;

    Packets p;
    if (s->idle || again) {
        if (!s->idle) p.wait_for_waves();
        p.drop_caches(true);
    } else if (after == After::all) {
        p.wait_for_waves();
        p.drop_caches(false);
    }
    const Kernel& l = s->last;
    if (k.code != l.code || k.rsrc1 != l.rsrc1 || k.rsrc2 != l.rsrc2 || k.rsrc3 != l.rsrc3 || lanes != s->last_lanes) p.kernel(k, lanes);
    s->last = k, s->last_lanes = lanes, s->idle = false;
    p.dispatch(reinterpret_cast<uint64_t>(to), groups);
    s->put(p);
    s->submit();
}

void Gpu::wait(double seconds) {
    s->usable();
    if (s->idle) return;
    const uint32_t m = s->mark(true);
    s->submit();
    s->until(m, seconds);
    s->idle = true;
}

}  // namespace amd_direct
