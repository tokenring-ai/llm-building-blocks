// The scores of ../../SPEC.md, and what the shaders here share.
const uint SOFTMAX = 0, SIGMOID = 1, SQRT_SOFTPLUS = 2, SIGMOID_LOGIT_BIAS = 3, SOFTMAX_OF_PICKS = 4;
// SOFTMAX_OF_PICKS is the softmax ranked by its logits, which needs no sum over all experts. It is right where the weights are
// normalised, there is no bias, and `eps` is too small to be seen beside that sum; it leaves `eps` out.
bool by_logit(uint score) { return score == SIGMOID_LOGIT_BIAS || score == SOFTMAX_OF_PICKS; }
const uint MINUS_INFINITY = 0xff800000u;  // by its bits: arithmetic with infinities need not be right

// The exponential, good to about one unit in the last place; Vulkan's own may be off by more with every unit of x.
float exp_exact(float x) {
    x = clamp(x, -104.0, 88.0);  // of the scores here none is larger
    const float n = roundEven(x * 1.44269504);
    precise float r = fma(n, -0.693145752, x);
    r = fma(n, -1.42860677e-6, r);
    float p = 1.0 / 5040.0;
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    const int e = int(n), a = e / 2;  // in two steps: 2^e itself may be subnormal
    return p * uintBitsToFloat(uint(a + 127) << 23) * uintBitsToFloat(uint(e - a + 127) << 23);
}
float sigmoid(float x) { return x < -87.0 ? exp_exact(x) : 1.0 / (1.0 + exp_exact(-x)); }

// sqrt(ln(1 + exp(v))). With h = exp(-|v| / 2) and t = h * h it is sqrt(v + ln(1 + t)) above 0 and h * sqrt(ln(1 + t) / t) below,
// where neither 1 + exp(v) can lose exp(v) nor exp(v) vanish before the score does.
// ln(1 + t) = 2 atanh(z), z = t / (2 + t) <= 1 / 3; atanh(z) / z is a polynomial in z^2 here, good to 6e-9.
float sqrt_softplus(float v) {
    const float h = exp_exact(-0.5 * abs(v)), t = h * h, d = 1.0 / (2.0 + t), z = t * d, w = z * z;
    float p = fma(0.14005996, w, 0.14000902);
    p = fma(p, w, 0.20010763);
    p = fma(p, w, 0.3333321);
    const float ratio = 2.0 * d * fma(p, w, 1.0);  // ln(1 + t) / t
    return v > 0.0 ? sqrt(fma(t, ratio, v)) : h * sqrt(ratio);
}

float score_of(uint score, float v) { return score == SQRT_SOFTPLUS ? sqrt_softplus(v) : sigmoid(v); }

// x added to a sum, whose rounding errors are kept.
struct Sum {
    float total, lost;
};
void add(inout Sum s, float x) {
    precise const float next = s.total + x, back = next - s.total;
    precise const float error = (s.total - (next - back)) + (x - back);
    s.lost += error;
    s.total = next;
}
