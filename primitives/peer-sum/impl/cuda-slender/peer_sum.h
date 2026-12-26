// The sum of two GPUs' partial results on both of them: y[0] = y[1] = x[0] + x[1], float32, exact.
// From SlenderEngine (MIT, see LICENSE and impl.json).
//
// One kernel on each card: it copies x to a buffer in its own memory, tells the other card, waits for the other card's word, and
// adds what it reads directly from the other card's buffer. Best for small sums: the hidden states of a few tokens.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace slender {

class PeerSum {
public:
    static constexpr size_t kCapacity = size_t(2) << 20;

    // True if each card can read and write the other's memory.
    static bool reachable(int card0, int card1);

    // Buffers on both cards: 2 * capacity * 4 bytes each. Larger sums are cut into pieces of that size. `seconds` is how long a
    // kernel waits for the other card, whose earlier work in its stream must be done by then. Throws std::runtime_error.
    PeerSum(int card0, int card1, size_t capacity = kCapacity, double seconds = 2.0);
    ~PeerSum();
    PeerSum(const PeerSum&) = delete;
    PeerSum& operator=(const PeerSum&) = delete;

    // Queues one exchange of n values on both cards; streams[c] belongs to card c. y[c] may be x[c]. x and y need the alignment of
    // a float; a multiple of 16 bytes is faster. After it, in stream order, x may be overwritten and y read.
    void sum(const float* const x[2], float* const y[2], size_t n, const cudaStream_t streams[2]);

    // One card's half, for a thread for each card or for capture in a CUDA graph: all counters are on the cards. Both cards
    // must make the same exchanges in the same order, with every exchange of a card in the same stream.
    void sum_rank(int rank, const float* x, float* y, size_t n, cudaStream_t stream);

    // True once a block of a kernel has waited in vain. Reads host memory only, and is up to date for all work that the caller has
    // waited for: ask before you use a result. Such a block fills its part of y with NaN, in all later exchanges at once
    // and without waiting again. This object is then of no more use, because the cards may have counted differently. Make a new one.
    bool timed_out() const;

private:
    struct Side {
        int card = -1;
        float* buffer[2] = {};       // for exchanges of even and odd number
        uint32_t* flags = nullptr;   // [2][blocks], written by the other card: the number of its last exchange in this buffer
        uint32_t* counts = nullptr;  // [blocks] exchanges so far, and whether the block has waited in vain
        long long limit = 0;         // clock cycles
    };
    void release();
    Side side_[2];
    size_t capacity_ = 0;
    uint32_t* timed_out_ = nullptr;  // [2], pinned host memory
};

}  // namespace slender
