// Greedy tokens of a drafter's logits on one thread, AVX-512 and AMX. Formulas and byte layouts: ../../SPEC.md.
//
// Weights are read as they lie in the checkpoint, at any alignment. Nothing is allocated or kept between calls. For several
// threads, give each its own tokens of the vocabulary (W2, logits and ids from there on) and take the best of their results, step by step.
#pragma once
#include <cstddef>
#include <cstdint>

namespace draft_head {

enum Format { Q8_0 = 8, BF16 = 30 };  // ggml's numbers

struct Head {
    Format format;
    int v, r, k;         // tokens, rank (a multiple of 32, at most 1024), width of the hidden states
    const uint16_t* W1;  // bfloat16 [vocabulary][r]
    const void* W2;      // [v][r], bfloat16 or GGUF's Q8_0
    const int* ids;      // null, or [v]: the vocabulary's number of each token
    const float* conf;   // [k + r], or null: no confidence is written
    float conf_bias;
};

// Whether this CPU has AVX-512 F, BW, VL and BF16. Also finds out whether it has AMX-BF16 and asks Linux for the permission to use it,
// which it gives to the process: call it once before anything else and before the threads start. Without AMX everything works, several
// sequences slower.
bool available();

// logits [b][steps][v], hidden [b][steps][k], first [b] -> token, logit and confidence [b][steps]. Up to 16 sequences share a pass
// over W2.
void markov(const Head& h, const float* logits, const float* hidden, const int* first, int b, int steps, int* token, float* logit, float* confidence);

// logits [m][v], rows `ldl` floats apart -> token [m]. `ids`: null, or [v].
void argmax(const float* logits, size_t ldl, int m, int v, const int* ids, int* token);

}  // namespace draft_head
