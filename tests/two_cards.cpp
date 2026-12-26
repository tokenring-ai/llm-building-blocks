// SPDX-License-Identifier: MIT
// A plugin for test_two_cards.py: the sum of two "cards" that are only host memory. LBB_FAKE_CARDS is how many there are,
// and LBB_FAKE_WRONG makes the second card's result wrong.
#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>

#include "plugin.h"

namespace {
struct State {
    std::vector<float> x[2], y[2];
};
int cards() {
    const char* n = std::getenv("LBB_FAKE_CARDS");
    return n ? std::atoi(n) : 0;
}
}  // namespace

extern "C" {
int lbb_abi(void) { return LBB_ABI; }
#ifndef NO_OPEN_DEVICES
int lbb_open_devices(const lbb_case* c, const int* devices, int n_devices, void** state, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        if (n_devices != 2) throw lbb::Unsupported("two cards, not " + std::to_string(n_devices));
        for (int i = 0; i < 2; ++i)
            if (devices[i] >= cards()) throw lbb::Unavailable("no device " + std::to_string(devices[i]));
        const int64_t count = int64_t(lbb::param(*c, "n"));
        const float* x = lbb::input(*c, "x", 2 * count);
        State* s = new State;
        for (int i = 0; i < 2; ++i) s->x[i].assign(x + i * count, x + (i + 1) * count);
        *state = s;
    });
}
#endif
int lbb_run(void* p, int reps, char*, size_t) {
    State* s = static_cast<State*>(p);
    std::this_thread::sleep_for(std::chrono::milliseconds(reps));
    for (int i = 0; i < 2; ++i) {
        s->y[i] = s->x[0];
        for (size_t j = 0; j < s->y[i].size(); ++j) s->y[i][j] += s->x[1][j];
    }
    if (std::getenv("LBB_FAKE_WRONG")) s->y[1][0] += 1;
    return LBB_OK;
}
int lbb_read(void* p, const lbb_case* c, char* err, size_t n) {
    return lbb::guard(err, n, [&] {
        State* s = static_cast<State*>(p);
        const size_t count = s->x[0].size();
        float* y = lbb::output(*c, "y", int64_t(2 * count));
        for (int i = 0; i < 2; ++i) std::memcpy(y + i * count, s->y[i].data(), count * sizeof(float));
    });
}
void lbb_close(void* p) { delete static_cast<State*>(p); }
int lbb_hardware(int device, char* text, size_t n) {
    std::snprintf(text, n, "Fake %d\t1.0", device);
    return LBB_OK;
}
}
