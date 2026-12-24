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
float silu(float x) { return x * sigmoid(x); }
