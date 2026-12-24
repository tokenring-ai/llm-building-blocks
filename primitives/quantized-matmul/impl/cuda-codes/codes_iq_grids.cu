#include "codes_launch.cuh"

bool gguf_codes::run_iq_grids(int type, Call& c) {
    switch (type) {
        case F_IQ3XXS: run<F_IQ3XXS>(c); return true;
        case F_IQ3S: run<F_IQ3S>(c); return true;
        case F_IQ2S: run<F_IQ2S>(c); return true;
        default: return false;
    }
}
