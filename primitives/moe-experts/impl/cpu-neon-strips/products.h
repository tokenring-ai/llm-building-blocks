// One expert's matrix, in strips of 16 rows (strips.h), times the activations of a few tokens, on one thread of an Arm CPU with
// NEON's 8-bit dot products (dotprod).
#pragma once
#include "strips.h"

namespace moe_strips {

constexpr int DIGITS = 4;             // 8-bit integers that stand for an activation
constexpr int LINES = 32;             // of digits at once: a block's unpacked codes and its digits stay in the L1 cache
constexpr int TOKENS = LINES / DIGITS;  // at once
constexpr int BLOCK = 128;            // columns at most that share a scale of the activations
constexpr int MOST_SINGLES = 4;       // of a token in a block

// What a token has for a block of columns: its digits' scales, their sums, scale * sum, and the total of these.
struct Token {
    float scale[4], sum[4], all[4], total, unused[3];
};
// The same of a pair of lines, as smmla puts them.
struct Pair {
    float scale[4], sum[4], all[4];
};
struct Single {
    int token, column;
    float value;
};

// Activations as digits, for any matrix with `columns` columns and `group` of them a scale.
struct Rounded {
    int count, blocks, alone;
    bool pairs;
    Token* tokens;     // [blocks][count]
    Pair* two;         // [blocks][lines / 2]
    Single* singles;   // values far above the rest of their block, by themselves
    int8_t* q;         // [blocks][lines][columns of the block]
};
size_t rounded_bytes(const Strips& s, int columns);
// x [count][columns], finite, count <= TOKENS. `memory`: rounded_bytes, aligned to 64. i8mm: for smmla.
Rounded round(const Strips& s, int columns, const float* x, int count, void* memory, bool i8mm);

// y [count][l.rows] = x W^T. `expert`: the strips of one expert.
void multiply(const Layout& l, const uint8_t* expert, const Rounded& x, float* y);

bool available();  // this CPU has dotprod
bool i8mm_available();

}  // namespace moe_strips
