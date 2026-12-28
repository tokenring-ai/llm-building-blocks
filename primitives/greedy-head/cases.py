# SPDX-License-Identifier: MIT
"""Test cases, benchmark cases, the accuracy bound and the acceptance rule of the greedy head."""
import pathlib
import runpy

import numpy as np

REF = runpy.run_path(str(pathlib.Path(__file__).with_name("reference.py")))
Q8_0, Q4_K, Q5_K, Q6_K = TYPES = 8, 12, 13, 14
BF16 = 30
CENTRE = {Q8_0: 0, Q4_K: 8, Q5_K: 16, Q6_K: 32}  # the code of a weight near zero
WIDTH = {Q8_0: 50, Q4_K: 3, Q5_K: 6, Q6_K: 12}  # codes for one standard deviation of the weights
LAST = {Q8_0: 127, Q4_K: 15, Q5_K: 31, Q6_K: 63}

# How much smaller the chosen row's product is than the largest, in units of sum |w| |x| of the largest.
# One float32 rounding is 6e-8. See SPEC.md for what the bound is for.
BOUNDS = {"argmax": {"row": 1e-6}, "argmax_f32": {"row": 1e-6}}
BOUNDS["within_f32"] = {"count": 1e-6, "row": 1e-6, "logit": 1e-6}
BENCH_PARAMS = ("m", "type", "n", "k", "peak", "gap", "most")

NORMAL, COPIES, NEAR, NEGATIVE, WILD, END, LOW, CLOSE, SPARSE, LOW3 = range(10)  # the parameter `data`


def pack(type, q, d, sc, mn, dmin):
    """Codes [blocks][columns] -> GGUF bytes. sc and mn: [blocks][8] or, for Q6_K, [blocks][16]."""
    b = np.zeros((len(q), REF["BLOCK"][type][1]), np.uint8)
    half = lambda v: np.asarray(v).astype("<f2").reshape(-1, 1).view(np.uint8)
    if type == Q8_0:
        b[:, :2], b[:, 2:] = half(d), q.astype(np.int8).view(np.uint8)
        return b
    q = q.astype(np.int32)
    if type == Q6_K:
        c = q.reshape(-1, 2, 4, 32)
        b[:, :128] = (c[:, :, :2] & 15 | (c[:, :, 2:] & 15) << 4).reshape(-1, 128)
        b[:, 128:192] = (c >> 4 << 2 * np.arange(4)[:, None]).sum(axis=2).reshape(-1, 64)
        b[:, 192:208], b[:, 208:] = sc.astype(np.int8).view(np.uint8), half(d)
        return b
    b[:, :2], b[:, 2:4] = half(d), half(dmin)
    b[:, 4:8] = sc[:, :4] | sc[:, 4:] >> 4 << 6
    b[:, 8:12] = mn[:, :4] | mn[:, 4:] >> 4 << 6
    b[:, 12:16] = sc[:, 4:] & 15 | (mn[:, 4:] & 15) << 4
    c = q.reshape(-1, 4, 2, 32)
    b[:, -128:] = (c[:, :, 0] & 15 | (c[:, :, 1] & 15) << 4).reshape(-1, 128)
    if type == Q5_K:
        b[:, 16:48] = (q.reshape(-1, 8, 32) >> 4 << np.arange(8)[:, None]).sum(axis=1)
    return b


def blocks(type, w, rng, wild=False):
    """Blocks whose weights are about 0.02 * w, [blocks][columns]. `wild`: any code, scales of very
    different sizes, some negative, zero or subnormal."""
    count, columns = w.shape
    q = np.clip(np.rint(w * WIDTH[type]) + CENTRE[type], -128 if type == Q8_0 else 0, LAST[type])
    sc, mn = np.full((count, 16 if type == Q6_K else 8), 32), np.full((count, 8), 32)
    d = np.full(count, 0.02 / WIDTH[type] / (1 if type == Q8_0 else 32))
    dmin = d * CENTRE[type]
    if wild:
        q = rng.integers(-128 if type == Q8_0 else 0, LAST[type] + 1, w.shape)
        sc = rng.integers(-128 if type == Q6_K else 0, 128 if type == Q6_K else 64, sc.shape)
        mn = rng.integers(0, 64, mn.shape)
        d = d * np.exp(rng.normal(0, 1, count)) * np.where(rng.integers(0, 4, count) == 0, -1, 1)
        kind = rng.integers(0, 32, count)
        d = np.where(kind == 0, 0, np.where(kind == 1, 5e-6, d))
        dmin = d * CENTRE[type] * rng.uniform(0.8, 1.2, count)
    return pack(type, q, d, sc, mn, dmin)


def low_bits(p, rng):
    """Rows that a bound from the codes' highest 4 bits puts in the wrong order or cannot tell apart. The columns' signs aside, a code
    is `base`, a multiple of 2^b, plus something, b being the bits below the highest 4.
    LOW: a token's winner has 2^b - 1 more than `base` everywhere; another row has 2^b more in most columns and nothing in the rest.
    That one's highest bits are larger, its product is smaller. LOW3 (Q6_K) is the same with b = 3, for a bound from the highest 3 bits: the winner
    lies on the bound. CLOSE: all rows have 0 to 2^b - 1 more, and one row the most everywhere."""
    m, n, k, type = p["m"], p["n"], p["k"], p["type"]
    low, step = p["data"] in (LOW, LOW3), 8 if p["data"] == LOW3 else {Q8_0: 16, Q4_K: 1, Q5_K: 2, Q6_K: 4}[type]
    most, base = max(step - 1, 1), CENTRE[type] + {Q8_0: 16, Q4_K: 4, Q5_K: 8, Q6_K: 16}[type]
    sign = np.where(rng.integers(0, 2, (m, k)) == 0, -1, 1)
    if low:
        sign[0] = 1  # a bound that is off by a share of the sum of x shows only where that sum is large
    x = rng.uniform(0.9, 1, (m, k))
    mirror = lambda code, s: np.where(s > 0, code, 2 * CENTRE[type] - 1 - code)
    if low:
        more = np.where(np.arange(k) % 20 < (17 if step == 8 else {Q8_0: 18, Q5_K: 9, Q6_K: 14}[type]), step, 0)
        q = rng.integers(CENTRE[type] - step, CENTRE[type] + step, (n, k))
        rows = rng.permutation(np.arange(1, n - 1))
        winner, other = np.r_[n - 1, 0, rows][:m], rows[-m:]
        for t in range(m):
            q[winner[t]], q[other[t]] = mirror(base + most, sign[t]), mirror(base + more, sign[t])
    else:
        sign[:] = sign[0]
        q = mirror(base + rng.integers(0, most + 1, (n, k)), sign[0])
        winner, other = rng.permutation(n)[:2]
        q[winner] = mirror(np.full(k, base + most), sign[0])
        q[other] = np.where(np.arange(k) % 16 == 0, mirror(np.full(k, base), sign[0]), q[winner])
    columns = REF["BLOCK"][type][0]
    count = n * k // columns
    full = lambda v, width: np.full((count, width), v)
    d = np.full(count, 0.02 / WIDTH[type] / (1 if type == Q8_0 else 32))
    W = pack(type, q.reshape(count, columns), d, full(32, 16 if type == Q6_K else 8), full(32, 8), d * CENTRE[type])
    return x * sign, W.reshape(n, -1)


def codes(x):
    """[m][k] -> 8-bit codes for every 32 columns, with a float16 scale."""
    x = x.reshape(-1, 32)
    d = (abs(x).max(axis=1) / 127).astype(np.float16)
    return np.clip(np.rint(x / d.astype(np.float64)[:, None]), -127, 127).astype(np.int8), d


def sparse(p, rng):
    """Rows with 4 weights that are not zero, whose products with the first token lie as close together as a few units of 1e-6 of the largest.
    A kernel that takes a weight as the sum of two larger numbers and adds each up for itself loses the order: both sums are large, not their total."""
    m, n, k, type = p["m"], p["n"], p["k"], p["type"]
    x = rng.uniform(0.5, 1, (m, k)) * np.where(rng.integers(0, 2, (m, k)) == 0, -1, 1)
    q, d = codes(x[:1])
    exact = (q * d.astype(np.float64)[:, None]).reshape(-1)
    many = 100 * n
    at = rng.permuted(np.tile(np.arange(0, k, k // 4), (many, 1)), axis=1) + rng.integers(0, k // 4, (many, 4))
    size = rng.integers(1, 4, (many, 4)) * np.where(exact[at] < 0, -1, 1)
    y = (exact[at] * size).sum(axis=1)
    order = np.argsort(-y, kind="stable")
    rows = rng.permutation(order[many // 2 : many // 2 + n])  # where they lie closest; nothing above them is in the matrix
    w = np.full((n, k), CENTRE[type])
    w[np.arange(n)[:, None], at[rows]] += size[rows]
    columns = REF["BLOCK"][type][0]
    count = n * k // columns
    scale = np.full(count, 0.02 / WIDTH[type] / (1 if type == Q8_0 else 32))
    full = lambda width: np.full((count, width), 32)
    return x, pack(type, w.reshape(count, columns), scale, full(16 if type == Q6_K else 8), full(8), scale * CENTRE[type]).reshape(n, -1)


def bf16(w):
    """The bfloat16 numbers nearest to w, as bits; those below the normal numbers become 0."""
    b = np.asarray(w, np.float32).view(np.uint32)
    b = b + 0x7FFF + (b >> 16 & 1) >> 16
    return np.where(b & 0x7F80, b, 0).astype("<u2")


def float_tensors(p, rng):
    """The same kinds of data for BF16 weights and float32 activations."""
    m, n, k, data = p["m"], p["n"], p["k"], p["data"]
    x = rng.normal(0, 1, (m, k))
    # A row is a stretch of a long list of random numbers: new ones for each row of a vocabulary would take minutes.
    pool = rng.normal(0, 0.02, 2**21)
    if data == WILD:  # sizes over 33 powers of two, and zeros of both signs
        x *= np.exp2(rng.integers(-12, 13, (m, k)))
        x[:, k // 3] *= 300
        kind = rng.integers(0, 16, len(pool))
        pool = np.where(kind == 0, 0.0, np.where(kind == 1, -0.0, np.sign(pool) * np.exp2(rng.uniform(-40, -7, len(pool)))))
    pool = bf16(pool)
    at = rng.integers(0, len(pool) - k, n)
    W = np.empty((n, k), "<u2")
    for r in range(n):
        W[r] = pool[at[r] : at[r] + k]
    winner = rng.permutation(n)[:m] if n >= m else rng.integers(0, n, m)
    if data == END:
        winner[:] = n - 1
    if data == WILD:  # every 64 rows have another size; the largest logits are not where the largest weights are
        size = rng.integers(-60, 1, n // 64 + 1).repeat(64)[:n]
        size[rng.integers(0, n, n // 8 + 1) // 64 * 64] = 0
        W = np.where(W & 0x7FFF, W + (size.reshape(-1, 1) << 7), W).astype("<u2")
    sign = -1 if data == NEGATIVE else 1
    if p["peak"]:
        for t, row in enumerate(winner):
            w = p["peak"] * x[t] / x[t].std() + (1 - p["peak"] ** 2) ** 0.5 * rng.normal(0, 1, k)
            W[row] = bf16(0.02 * sign * w)
            if data in (COPIES, NEAR):
                others = rng.integers(0, n, 3)
                W[others] = W[row]
                if data == NEAR:  # one weight's last bit differs
                    W[others[0], 1] ^= 1
    if data == NEGATIVE:  # every row points away from every token
        x[:] = x[0]
        away = bf16(-0.02 * (0.5 * x[0] + 0.8 * rng.normal(0, 1, (min(n, 64), k))))
        W = away[rng.integers(0, min(n, 64), n)]
    if data in (LOW, CLOSE):
        # A mantissa is 128 + 32 a + b: a bound from a, the first 2 bits after the leading one, puts these rows in the wrong order.
        # LOW: a token's winner has a = 1, b = 31 everywhere; another row has a = 2, b = 0 in 9 of 10 columns and a = 1, b = 0 in the
        # rest. CLOSE: all rows have a = 1 and any b, and one row b = 31 everywhere.
        s = np.where(rng.integers(0, 2, (m, k)) == 0, -1, 1)
        x = rng.uniform(0.9, 1, (m, k))
        if data == LOW:
            s[0] = 1
            W = bf16(np.ldexp(rng.integers(-255, 256, (n, k)) * (rng.integers(0, 8, (n, k)) == 0), -14))
            rows = rng.permutation(np.arange(1, n - 1))
            first, other = np.r_[n - 1, 0, rows][:m], rows[-m:]
            W[first] = bf16(np.ldexp(s * 191.0, -14))
            W[other] = bf16(np.ldexp(s * np.where(np.arange(k) % 10 < 9, 192.0, 160.0), -14))
        else:
            s[:] = s[0]
            W = bf16(np.ldexp(s[0] * rng.integers(160, 192, (n, k)), -14))
            first, other = rng.permutation(n)[:2]
            W[first] = bf16(np.ldexp(s[0] * 191.0, -14))
            W[other] = np.where(np.arange(k) % 16 == 0, bf16(np.ldexp(s[0] * 160.0, -14)), W[first])
        x = x * s
        if data == LOW:  # each token twice as large as the one before: a bound with another token's norm is too low
            x *= np.exp2(np.arange(m))[:, None]
    if data == WILD:
        if m > 2:
            x[m // 2] = 0  # every row ties
        for r in range(0, n, 64):  # 2^37 between the exponents of 64 rows, no more: see SPEC.md
            e = W[r : r + 64] >> 7 & 255
            W[r : r + 64][e < max(int(e.max()) - 37, 1)] &= 0x8000
    return {"W": np.ascontiguousarray(W).view(np.uint8).reshape(-1), "x": x.astype(np.float32).reshape(-1)}


def gaps(p, t):
    """within_f32: each token's gap. `rows` 0: about `gap`. Otherwise so that that many rows belong, or a multiple of it for some tokens, with
    the limit halfway between two logits; if it is negative, the limit is the last row's logit itself, which is too close to decide."""
    m, n, rows = p["m"], p["n"], abs(p["rows"])
    if not rows:
        return (p["gap"] * np.array([1, 0.5, 2, 0.1])[np.arange(m) % 4]).astype(np.float32)
    out = np.zeros(m, np.float32)
    y = REF["products"](p, t)
    for i in range(m):
        v = np.sort(y[:, i])[::-1]
        last = min(rows * (1 + i % 3), n) - 1
        below = v[last + 1 :][v[last + 1 :] < v[last]]
        out[i] = v[0] - (v[last] if p["rows"] < 0 or not len(below) else (v[last] + below[0]) / 2)
    return out


def tensors(op, p, rng):
    if op == "within_f32":
        t = float_tensors(p, rng)
        return {**t, "gap": gaps(p, t)}
    if op == "argmax_f32":
        return float_tensors(p, rng)
    m, n, k, type, data = p["m"], p["n"], p["k"], p["type"], p["data"]
    columns, size = REF["BLOCK"][type]
    x = rng.normal(0, 1, (m, k))
    if data == WILD:
        x *= np.exp(rng.normal(0, 1, (m, k // 32))).repeat(32, axis=1)
        x[:, k // 3] *= 300
    # A vocabulary's rows are drawn from a pool of blocks: random numbers for each would take minutes.
    per_row = k // columns
    pool = blocks(type, rng.normal(0, 1, (min(8192, n * per_row), columns)), rng, data == WILD)
    W = pool[rng.integers(0, len(pool), n * per_row)].reshape(n, per_row * size)
    # Each token's winner: a row that points towards the token, `peak` is the cosine between them.
    winner = rng.permutation(n)[:m] if n >= m else rng.integers(0, n, m)
    if data == END:
        winner[:] = n - 1
    sign = -1 if data == NEGATIVE else 1
    if p["peak"]:
        for t, row in enumerate(winner):
            w = p["peak"] * x[t] / x[t].std() + (1 - p["peak"] ** 2) ** 0.5 * rng.normal(0, 1, k)
            W[row] = blocks(type, sign * w.reshape(-1, columns), rng).reshape(-1)
            if data in (COPIES, NEAR):
                others = rng.integers(0, n, 3)
                W[others] = W[row]
                if data == NEAR:  # one code differs by one
                    W[others[0], 2 if type == Q8_0 else 16 if type != Q6_K else 0] ^= 1
    if data == NEGATIVE:  # every row points away from every token
        x[:] = x[0]
        away = blocks(type, -(0.5 * x[0] + 0.8 * rng.normal(0, 1, (min(n, 64), k))).reshape(-1, columns), rng)
        W = away.reshape(-1, W.shape[1])[rng.integers(0, min(n, 64), n)]
    if data in (LOW, CLOSE, LOW3):
        x, W = low_bits(p, rng)
    if data == SPARSE:
        x, W = sparse(p, rng)
    q, d = codes(x)
    if data == WILD and m > 2:
        q.reshape(m, k)[m // 2] = 0  # a token that is all zero: every row ties
        d.reshape(m, -1)[m // 2] = 0
    return {"W": W.reshape(-1), "xq": q.reshape(-1), "xd": d.view(np.uint16)}


def within_errors(p, t, got, want):
    """See SPEC.md. `count` and `row`: how far on the wrong side a row is that is in the list or not; `logit`: the largest error."""
    x, W, most, inf = REF["activations"](p, t), t["W"].reshape(p["n"], -1), p["most"], float("inf")
    error = {"count": 0.0, "row": 0.0, "logit": 0.0}

    def rows(i, which):
        """The products and s of these rows with token i."""
        step = max(1, 2**19 // p["k"])
        parts = [REF["decode"](p["type"], W[which[at : at + step]]) for at in range(0, len(which), step)]
        return np.concatenate([w @ x[i] for w in parts]), np.concatenate([abs(w) @ abs(x[i]) for w in parts])

    def wrong(kind, e):
        error[kind] = max(error[kind], float(e))

    for i in range(p["m"]):
        c, wanted = int(got["count"][i]), int(want["count"][i])
        if not 1 <= c <= p["n"]:
            return {**error, "count": inf}
        if c > most and c == wanted:
            continue
        listed = got["row"].reshape(-1, most)[i, :c].astype(np.int64)
        if c <= most:
            if listed[0] < 0 or listed[-1] >= p["n"] or (np.diff(listed) <= 0).any():
                return {**error, "row": inf}
            y, s = rows(i, listed)
            off = abs(got["logit"].reshape(-1, most)[i, :c].astype(np.float64) - y)
            wrong("logit", np.where(off > 0, off / np.maximum(s, np.finfo(np.float32).tiny), 0).max() if np.isfinite(off).all() else inf)
            if c == wanted and (listed == want["row"].reshape(-1, most)[i, :c]).all():
                continue
        y, s = rows(i, np.arange(p["n"]))  # the lists differ: is every difference too close to decide?
        best = int(y.argmax())
        side, unit = y - (y[best] - float(t["gap"][i])), np.maximum(s, s[best])
        side = np.divide(side, unit, out=np.where(side < 0, -inf, inf), where=unit > 0)
        if c > most:  # the c rows most likely to be in
            order = np.sort(side)[::-1]
            wrong("count", max(-order[c - 1], order[c] if c < p["n"] else 0))
            continue
        inside = np.zeros(p["n"], bool)
        inside[listed] = True
        differ = np.flatnonzero(inside != (side >= 0))
        if len(differ):
            wrong("row", abs(side[differ]).max())
        for r in differ:
            same = np.flatnonzero(W[:, 0] == W[r, 0])
            same = same[(W[same] == W[r]).all(axis=1)]
            if (inside[same] != inside[r]).any():
                return {**error, "row": inf}
    return error


def errors(op, p, inputs, got, want):
    if op == "within_f32":
        return within_errors(p, inputs, got, want)
    x, W = REF["activations"](p, inputs), inputs["W"].reshape(p["n"], -1)
    worst = 0.0
    for t, (g, w) in enumerate(zip(np.asarray(got["row"]).tolist(), want["row"].tolist())):
        if not 0 <= g < p["n"]:
            return {"row": float("inf")}
        if g == w:
            continue
        a, b = REF["decode"](p["type"], W[[g, w]])
        unit = max(float(abs(b) @ abs(x[t])), np.finfo(np.float32).tiny)
        worst = max(worst, float(b @ x[t] - a @ x[t]) / unit)
        same = np.flatnonzero(W[:, 0] == W[g, 0])
        if (W[same[same < g]] == W[g]).all(axis=1).any():  # of equal rows, the first
            return {"row": float("inf")}
    return {"row": worst}


def case(type, n, k, m, data=NORMAL, peak=0.4):
    return "argmax_f32" if type == BF16 else "argmax", {"type": type, "n": n, "k": k, "m": m, "data": data, "peak": peak}


def near(n, k, m, data=NORMAL, peak=0.4, gap=3.0, rows=0, most=4096):
    return "within_f32", {"type": BF16, "n": n, "k": k, "m": m, "data": data, "peak": peak, "gap": gap, "rows": rows, "most": most}


SHAPES = ((1, 256, 1), (15, 256, 2), (16, 512, 3), (17, 768, 8), (33, 1280, 9), (1000, 1024, 16), (4099, 2048, 17), (20011, 2560, 4))
TESTS = (
    [case(t, n, k, m) for t in TYPES for n, k, m in SHAPES]
    + [case(t, 5003, 1024, m, data) for t in TYPES for data in (COPIES, NEAR, NEGATIVE, WILD, END) for m in (1, 7, 16)]
    + [case(t, n, 1024, 5, data, 0.0) for t in TYPES for data in (NORMAL, WILD) for n in (31, 5003)]  # no clear winner
    + [case(t, 131072 + 5, 2048, 16) for t in TYPES]
    # tokens beyond 16 and 32 whose scales differ, where a mix-up of tokens shows in the choice
    + [case(t, 5003, 1024, m, WILD, 0.0) for t in TYPES for m in (18, 40)]
    # the winner's lead is in the bits below the highest 4
    + [case(t, n, k, m, LOW, 0.0) for t in (Q8_0, Q5_K, Q6_K) for n, k, m in ((5, 256, 1), (65, 1024, 2), (200, 2560, 5), (3001, 1024, 16))]
    + [case(Q6_K, n, k, m, LOW3, 0.0) for n, k, m in ((5, 256, 1), (65, 1024, 2), (200, 2560, 5), (3001, 1024, 16))]
    # every row can win: the winner is anywhere in the list of rows that are left
    + [case(t, n, 256, 1, CLOSE, 0.0) for t in TYPES for n in range(33, 73)]
    + [case(t, n, 1024, m, CLOSE, 0.0) for t in TYPES for n in (100, 2100) for m in (1, 3)]
    # nearly all weights are zero
    + [case(t, n, k, m, SPARSE, 0.0) for t in TYPES for n, k, m in ((40, 256, 1), (3001, 1024, 2), (5003, 4096, 5))]
    # float32 activations and BF16 weights
    + [case(BF16, n, k, m) for n, k, m in SHAPES + ((64, 1152, 2), (129, 896, 5), (300, 4096, 6), (300, 5120, 7), (131072 + 5, 2048, 16))]
    + [case(BF16, 5003, 1024, m, data) for data in (COPIES, NEAR, NEGATIVE, WILD, END) for m in (1, 7, 16)]
    + [case(BF16, n, 1024, m, data, 0.0) for data in (NORMAL, WILD) for n in (31, 5003) for m in (1, 5, 18)]
    + [case(BF16, n, k, m, LOW, 0.0) for n, k, m in ((5, 256, 1), (65, 1024, 2), (200, 2560, 5), (3001, 1024, 16))]
    + [case(BF16, n, 256, 1, CLOSE, 0.0) for n in range(33, 73)]
    + [case(BF16, n, 1024, m, CLOSE, 0.0) for n in (100, 2100) for m in (1, 3)]
    # all rows within a gap of the largest: one or a few
    + [near(n, k, m, most=64) for n, k, m in SHAPES + ((64, 1152, 2), (129, 896, 5), (300, 4096, 6), (300, 5120, 7))]
    + [near(131072 + 5, 2048, 16, rows=50)]
    # the winner and its copies alone (gap 0), and more rows, with the limit between two logits and on one
    + [near(5003, 1024, m, data, 0.4, rows=rows) for data in (COPIES, NEAR, NEGATIVE, WILD, END) for m in (1, 7) for rows in (-1, 20, -90)]
    # no clear winner; a token that is all zero
    + [near(n, 1024, m, data, 0.0, rows=rows, most=5003) for data in (NORMAL, WILD) for n in (31, 5003) for m in (1, 5, 18) for rows in (-1, 300)]
    # the order is in the low bits; many logits are close to the limit
    + [near(n, k, m, LOW, 0.0, rows=rows) for n, k, m in ((5, 256, 1), (65, 1024, 2), (3001, 1024, 16)) for rows in (1, -3)]
    + [near(n, 1024, m, CLOSE, 0.0, rows=rows) for n in (100, 2100) for m in (1, 3) for rows in (-1, 40, -700)]
    # as many rows as there is room for, one more, and many more
    + [near(5003, 1024, m, NORMAL, 0.0, rows=rows, most=100) for m in (1, 2) for rows in (100, 101, 1500)]
    + [near(5003, 1024, 2, NORMAL, 0.4, rows=2, most=1)]
    # every row: a gap larger than all differences
    + [near(n, 1024, 2, NORMAL, 0.4, gap=1e30, most=most) for n, most in ((255, 255), (256, 300), (5003, 5003), (5003, 5002))]
)
# A vocabulary of 248,320 tokens, as Qwen's; without a clear winner, bounds rule out little
BENCH = [case(t, 248320, 2048, m, NORMAL, peak) for t in TYPES + (BF16,) for m in (1, 16) for peak in (0.4, 0.0)]
BENCH += [near(248320, 2048, m, NORMAL, peak) for m in (1, 4, 16) for peak in (0.4, 0.15, 0.0)]
