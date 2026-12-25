// The wide residual on one CPU thread. Shapes and formulas: ../../SPEC.md. hc is 1 to 8. No alignment is needed and nothing
// past the end of a row is touched. The caller checks available() first.
#pragma once

namespace wide_residual_cpu {

constexpr int MAX_HC = 8;

bool available();  // AVX-512F

// One read: `weights` [hc] before the sigmoid, `norm` [h], and where the result goes, `x` [tokens][h].
struct Read {
    const float *weights, *norm;
    float* x;
};
// The write: outputs `y` and, unless null, `y2`, each [m][h]; `weights` and `retain` [hc] before the sigmoid.
struct Write {
    const float *y, *y2, *weights, *retain;
    float max_forget;
};

// `read` with n_reads 1 or 2. With `rows` not null, m rows of x: that of token rows[0], rows[1], ... (`read_rows`).
void read(const float* streams, const int* rows, int m, int hc, int h, const Read* reads, int n_reads, float eps);
// `write`, and with n_reads 1 or 2 `write_read`. `streams` [m][hc][h] is changed in place; x must not overlap it or y.
void write_read(float* streams, const Write& w, int m, int hc, int h, const Read* reads, int n_reads, float eps);

}  // namespace wide_residual_cpu
