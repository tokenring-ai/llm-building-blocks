// SPDX-License-Identifier: MIT
// What an implementation's binding.cpp exports so the harness can run it.
//
// Only binding.cpp includes this file. The kernel files beside it must build without it, so that
// anyone can take them into their own engine.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#define LBB_ABI 1
#define LBB_OK 0
#define LBB_UNSUPPORTED 1  // outside what the implementation handles: refused, nothing was run
#define LBB_ERROR 2
#define LBB_UNAVAILABLE 3  // this machine lacks the hardware; the case itself may be fine

extern "C" {
typedef struct {
    const char* name;
    double value;
} lbb_param;

typedef struct {
    const char* name;
    int64_t count;  // elements
    float* data;    // host memory, owned by the harness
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
// Run the operation `reps` times in a row and return once all of it has finished. This is timed.
int lbb_run(void* state, int reps, char* err, size_t err_len);
// Copy the outputs to the host arrays of `c`.
int lbb_read(void* state, const lbb_case* c, char* err, size_t err_len);
void lbb_close(void* state);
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

inline const lbb_tensor& find(const lbb_tensor* t, int n, const char* name, int64_t count) {
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].name, name)) {
            if (t[i].count != count)
                throw std::runtime_error(std::string(name) + ": " + std::to_string(t[i].count) + " elements, expected " +
                                         std::to_string(count));
            return t[i];
        }
    throw std::runtime_error(std::string("missing tensor ") + name);
}
inline const float* input(const lbb_case& c, const char* name, int64_t count) {
    return find(c.inputs, c.n_inputs, name, count).data;
}
inline float* output(const lbb_case& c, const char* name, int64_t count) {
    return find(c.outputs, c.n_outputs, name, count).data;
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
