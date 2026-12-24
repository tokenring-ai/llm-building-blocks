#include "codes_launch.cuh"

bool gguf_codes::run_legacy(int type, Call& c) {
    switch (type) {
        case F_Q4_0: run<F_Q4_0>(c); return true;
        case F_Q4_1: run<F_Q4_1>(c); return true;
        case F_Q5_0: run<F_Q5_0>(c); return true;
        case F_Q5_1: run<F_Q5_1>(c); return true;
        case F_Q8_0: run<F_Q8_0>(c); return true;
        default: return false;
    }
}
