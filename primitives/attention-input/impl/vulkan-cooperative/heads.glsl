// The end of the step for one head of one token, by a subgroup of 32: bias, the head's norm, the rotation (../../SPEC.md). The shader defines
// PRODUCT(j), channel j of the head as it comes from the matrix, times the input's norm; `p` has the names used here.
void write_head(uint t, uint head) {
    const uint lane = gl_SubgroupInvocationID, half_ = p.rot / 2, first = head * p.dim, to = (t * p.heads + head) * p.dim;
#define BIASED(J) (PRODUCT(J) + (given(p.bias) ? Floats(p.bias).v[first + (J)] : 0.0))
    float by = 1.0;
    if (given(p.norm)) {
        float squares = 0.0;
        for (uint j = lane; j < p.dim; j += 32) {
            const float v = BIASED(j);
            squares = fma(v, v, squares);
        }
        by = inversesqrt(subgroupAdd(squares) / float(p.dim) + p.head_eps);
    }
#define VALUE(J) (given(p.norm) ? BIASED(J) * by * Floats(p.norm).v[J] : BIASED(J))
    const uint row = half_ > 0 ? Words(p.pos).v[t] * half_ : 0;
    for (uint j = lane; j < p.dim; j += 32) {
        float v = VALUE(j);
        if (j < p.rot) {
            const bool low = p.adjacent != 0 ? j % 2 == 0 : j < half_;
            const uint pair = p.adjacent != 0 ? j ^ 1 : low ? j + half_ : j - half_, i = p.adjacent != 0 ? j / 2 : j % half_;
            const float other = VALUE(pair), c = Floats(p.rope).v[2 * (row + i)], s = Floats(p.rope).v[2 * (row + i) + 1];
            v = low ? fma(v, c, -other * s) : fma(other, s, v * c);
        }
        ToFloats(p.to).v[to + j] = v;
    }
}
