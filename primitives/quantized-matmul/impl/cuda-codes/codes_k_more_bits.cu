#include "codes_launch.cuh"

bool gguf_codes::run_k_more_bits(int type, Call& c) {
    switch (type) {
        case F_Q4K: run<F_Q4K>(c); return true;
        case F_Q5K: run<F_Q5K>(c); return true;
        case F_Q6K: run<F_Q6K>(c); return true;
        default: return false;
    }
}
