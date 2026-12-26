// SPDX-License-Identifier: MIT
// What an implementation's binding (binding.cpp, or binding.mm for Metal) exports so the harness can run it.
//
// Only the binding includes this file. The kernel files beside it must build without it, so that
// anyone can take them into their own engine.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#define LBB_ABI 2
#define LBB_OK 0
#define LBB_UNSUPPORTED 1  // outside what the implementation handles: refused, nothing was run
#define LBB_ERROR 2
#define LBB_UNAVAILABLE 3  // this machine lacks the hardware; the case itself may be fine

// Element types of a tensor. LBB_U16 also carries float16 and bfloat16 bits.
enum { LBB_F32, LBB_I32, LBB_U8, LBB_I8, LBB_U16, LBB_I64 };

extern "C" {
typedef struct {
    const char* name;
    double value;
} lbb_param;

typedef struct {
    const char* name;
    int64_t count;  // elements
    int dtype;      // LBB_F32, ...
    void* data;     // host memory, owned by the harness
} lbb_tensor;

typedef struct {
    const char* op;
    int n_params, n_inputs, n_outputs;
    const lbb_param* params;
    const lbb_tensor* inputs;
    const lbb_tensor* outputs;
} lbb_case;

int lbb_abi(void);
// Allocate everything, copy the inputs in, and check the case is supported. Nothing is timed here.
int lbb_open(const lbb_case* c, int device, void** state, char* err, size_t err_len);
// Instead of lbb_open, only for an implementation with "devices": 2 in its impl.json: open one case on several cards, which
// are all different. Refuse with LBB_UNAVAILABLE if one of them is missing or they cannot reach each other's memory; never
// go through host memory or a single card instead. The other functions stay the same: one state stands for all the cards.
int lbb_open_devices(const lbb_case* c, const int* devices, int n_devices, void** state, char* err, size_t err_len);
// Run the operation `reps` times in a row and return once all of it has finished, on every card. This is timed.
int lbb_run(void* state, int reps, char* err, size_t err_len);
// Copy the outputs to the host arrays of `c`.
int lbb_read(void* state, const lbb_case* c, char* err, size_t err_len);
void lbb_close(void* state);
// Optional, except for ROCm, Vulkan and Metal: "GPU name\tdriver or system version", for recorded results.
int lbb_hardware(int device, char* text, size_t text_len);
}

namespace lbb {

struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Thrown from lbb_open when the machine cannot run the implementation at all.
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline double param(const lbb_case& c, const char* name) {
    for (int i = 0; i < c.n_params; ++i)
        if (!std::strcmp(c.params[i].name, name)) return c.params[i].value;
    throw std::runtime_error(std::string("missing parameter ") + name);
}

inline const char* dtype_name(int d) {
    static const char* names[] = {"float32", "int32", "uint8", "int8", "uint16", "int64"};
    return d >= 0 && d < 6 ? names[d] : "?";
}
template <class T>
struct dtype_of;
template <> struct dtype_of<float> { static constexpr int value = LBB_F32; };
template <> struct dtype_of<int32_t> { static constexpr int value = LBB_I32; };
template <> struct dtype_of<uint8_t> { static constexpr int value = LBB_U8; };
template <> struct dtype_of<int8_t> { static constexpr int value = LBB_I8; };
template <> struct dtype_of<uint16_t> { static constexpr int value = LBB_U16; };
template <> struct dtype_of<int64_t> { static constexpr int value = LBB_I64; };

template <class T>
T* find(const lbb_tensor* t, int n, const char* name, int64_t count) {
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].name, name)) {
            if (t[i].count != count)
                throw std::runtime_error(std::string(name) + ": " + std::to_string(t[i].count) + " elements, expected " +
                                         std::to_string(count));
            if (t[i].dtype != dtype_of<T>::value)
                throw std::runtime_error(std::string(name) + " is " + dtype_name(t[i].dtype) + ", expected " +
                                         dtype_name(dtype_of<T>::value));
            return static_cast<T*>(t[i].data);
        }
    throw std::runtime_error(std::string("missing tensor ") + name);
}
// The named tensor, checked for its element count and type: input<int32_t>(c, "ids", n).
template <class T = float>
const T* input(const lbb_case& c, const char* name, int64_t count) {
    return find<T>(c.inputs, c.n_inputs, name, count);
}
template <class T = float>
T* output(const lbb_case& c, const char* name, int64_t count) {
    return find<T>(c.outputs, c.n_outputs, name, count);
}

// Runs f, turning an exception into a status and a message.
template <class F>
int guard(char* err, size_t n, F&& f) {
    try {
        f();
        return LBB_OK;
    } catch (const Unsupported& e) {
        std::snprintf(err, n, "%s", e.what());
        return LBB_UNSUPPORTED;
    } catch (const Unavailable& e) {
        std::snprintf(err, n, "%s", e.what());
        return LBB_UNAVAILABLE;
    } catch (const std::exception& e) {
        std::snprintf(err, n, "%s", e.what());
        return LBB_ERROR;
    }
}

}  // namespace lbb
