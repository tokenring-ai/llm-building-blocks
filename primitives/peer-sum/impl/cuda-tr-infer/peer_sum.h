// The sum of two GPUs' partial results on both of them: y[0] = y[1] = x[0] + x[1], float32, exact.
// From tr-infer (MIT, see LICENSE and impl.json).
//
// Each card copies the other's x into its own memory with the driver's copy engine and then adds. CUDA events keep the order,
// so no kernel waits for the other card. Best for large sums: the hidden states of a prompt.
#pragma once
#include <cstddef>

#include <cuda_runtime.h>

namespace tr_infer {

class PeerSum {
public:
    // True if each card can read and write the other's memory.
    static bool reachable(int card0, int card1);

    // A buffer of `capacity` values on both cards. Throws std::runtime_error.
    PeerSum(int card0, int card1, size_t capacity);
    ~PeerSum();
    PeerSum(const PeerSum&) = delete;
    PeerSum& operator=(const PeerSum&) = delete;

    // Queues one exchange of n <= capacity values on both cards; streams[c] belongs to card c. y[c] may be x[c]. After it, in stream
    // order, x may be overwritten and y read. One thread at a time: a wait for an event means its last record, so the calls
    // of two exchanges must not mix.
    void sum(const float* const x[2], float* const y[2], size_t n, const cudaStream_t streams[2]);

private:
    struct Side {
        int card = -1;
        float* inbox = nullptr;           // the other card's values
        cudaEvent_t produced = nullptr;   // this card's x is ready
        cudaEvent_t copied = nullptr;     // this card has its copy of the other's x
    };
    void release();
    Side side_[2];
    size_t capacity_ = 0;
};

}  // namespace tr_infer
