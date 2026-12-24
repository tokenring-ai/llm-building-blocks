#include "codes_launch.cuh"

bool gguf_codes::run_iq_values(int type, Call& c) {
    switch (type) {
        case F_IQ4NL: run<F_IQ4NL>(c); return true;
        case F_IQ4XS: run<F_IQ4XS>(c); return true;
        case F_IQ1S: run<F_IQ1S>(c); return true;
        case F_IQ1M: run<F_IQ1M>(c); return true;
        default: return false;
    }
}
