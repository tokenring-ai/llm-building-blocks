// What happens between the products (../../SPEC.md). `act` and the arithmetic are those of the ROCm and CUDA implementations beside this.
float power(int e) { return uintBitsToFloat(uint(e + 127) << 23); }
// The exponential, good to about one unit in the last place; Vulkan's own may be off by more with every unit of x.
float exp_exact(float x) {
    x = clamp(x, -104.0, 88.0);
    const float n = roundEven(x * 1.44269504);  // x = n ln 2 + r
    precise float r = fma(n, -0.693145752, x);
    r = fma(n, -1.42860677e-6, r);
    float p = 1.0 / 5040.0;
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    const int a = int(n) / 2;  // in two steps: 2^n itself may be subnormal
    return fma(p, r, 1.0) * power(a) * power(int(n) - a);
}
float sigmoid(float v) { return v < -87.0 ? exp_exact(v) : 1.0 / (1.0 + exp_exact(-v)); }

// The probability that a normal number is below v. No form of it as 1 + something for v < 0: that would lose the digits far below 0.
float normal_below(float v) {
    const float a = min(abs(v), 15.0), t = (a - 3.0) / (a + 3.0);
    // e^(a^2 / 2) (a + 3) times the probability of being above a: a polynomial in t fitted for a in 0 .. 14, off by 1e-9 of it
    float f = 5.5243028e-5;
    f = fma(f, t, 1.32674715e-4);
    f = fma(f, t, -2.44924537e-4);
    f = fma(f, t, -1.03388249e-3);
    f = fma(f, t, 1.02452212e-3);
    f = fma(f, t, 6.96974294e-3);
    f = fma(f, t, -1.04624163e-2);
    f = fma(f, t, -4.72627431e-2);
    f = fma(f, t, 0.230017692);
    f = fma(f, t, -0.509332001);
    f = fma(f, t, 0.729083717);
    precise const float square = a * a, rest = fma(a, a, -square);
    const float above = f / (a + 3.0) * exp_exact(-0.5 * square) * (1.0 - 0.5 * rest);
    return v < 0.0 ? above : 1.0 - above;
}

const uint SILU = 0, GELU = 1, GELU_TANH = 2, SILU_CLAMPED = 3, SILU_CLAMPED_AFTER = 4, SWIGLU_OAI = 5;
float activate(uint act, float limit, float g, float u) {
    if (act == SILU) return g * sigmoid(g) * u;
    if (act == GELU) return g * normal_below(g) * u;
    if (act == GELU_TANH) return g * sigmoid(1.5957691216057308 * fma(0.044715 * g * g, g, g)) * u;
    u = clamp(u, -limit, limit);
    if (act == SILU_CLAMPED_AFTER) return min(g * sigmoid(g), limit) * u;
    g = min(g, limit);
    return act == SILU_CLAMPED ? g * sigmoid(g) * u : g * sigmoid(1.702 * g) * (u + 1.0);
}
