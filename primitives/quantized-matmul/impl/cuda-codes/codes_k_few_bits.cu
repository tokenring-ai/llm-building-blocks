#include "codes_launch.cuh"

bool gguf_codes::run_k_few_bits(int type, Call& c) {
    switch (type) {
        case F_Q2K: run<F_Q2K>(c); return true;
        case F_Q3K: run<F_Q3K>(c); return true;
        default: return false;
    }
}
