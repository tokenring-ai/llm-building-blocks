# SPDX-License-Identifier: MIT
"""The variance-normalised 4-bit / 2-bit key/value cache in float64: slow, plain, and the definition of a correct result."""
import numpy as np

T = 128  # positions of a tile
ITERATIONS = 8
KEY, VALUE = 0, 1
LEVELS = {KEY: 15, VALUE: 3}  # the largest code


def record_bytes(dim):
    """(bytes used, bytes from one record to the next)"""
    used = 96 * dim + 6 * dim + 6 * T
    if dim < 256:
        return used, -(-used // 8) * 8
    size = T
    while size < used:
        size *= 2
    return used, size


def f16(x):
    """Rounded to float16, halves to even; still float64."""
    return np.asarray(x, np.float64).astype(np.float16).astype(np.float64)


def signs(dim):
    """The Hadamard matrix of +1 and -1: entry i, j is (-1)^popcount(i & j)."""
    h = np.ones((1, 1))
    while len(h) < dim:
        h = np.block([[h, h], [h, -h]])
    return h


def rotate(x):
    """The normalised transform of the last axis. Its own inverse."""
    dim = x.shape[-1]
    return x @ signs(dim) / np.sqrt(dim)


def rotated_rows(x):
    """What encode works on: the transform with a factor rounded to float16, the result rounded to float16."""
    dim = x.shape[-1]
    return f16(x @ signs(dim) * f16(dim**-0.5))


# A plane is the keys or the values of one head in one tile, [T][dim]. Its two axes are balanced in turns;
# axis 1 of the arrays below is the token, axis 2 the channel.


def deviation(x, over):
    """Standard deviation with n - 1, along axis `over`."""
    return x.std(axis=over, ddof=1)


def spread(sd):
    """The largest of some deviations over the smallest."""
    return sd.max(axis=1) / np.maximum(sd.min(axis=1), 1e-8)


def unevenness(x):
    return spread(deviation(x, 2)) + spread(deviation(x, 1))


def updated(log_scale, sd):
    return np.clip(log_scale + np.log(np.clip(sd, 1e-3, 1e3)), -0.3, 10)


def balance(x, kind):
    """Rotated planes x [planes][T][dim] -> the token scales [planes][T] and channel scales [planes][dim]
    of the most even of the states 0 (all ones) to ITERATIONS."""
    log = {1: np.zeros(x.shape[:2]), 2: np.zeros((len(x), x.shape[2]))}  # by axis: token, channel
    order = (1, 2) if kind == KEY else (2, 1)

    def scaled():
        return x / np.exp(log[1])[:, :, None] / np.exp(log[2])[:, None, :]

    best = unevenness(x)
    kept = {axis: np.exp(v) for axis, v in log.items()}
    for _ in range(ITERATIONS):
        for axis in order:
            log[axis] = updated(log[axis], deviation(scaled(), 3 - axis))
        now = unevenness(scaled())
        better = now <= best  # of equal ones the later
        best = np.where(better, now, best)
        for axis in order:
            kept[axis] = np.where(better[:, None], np.exp(log[axis]), kept[axis])
    return kept[1], kept[2]


def quantize(x, token, channel, kind):
    """-> codes [planes][T][dim], and step and lowest value of each line, a channel of a key plane or a
    token of a value plane."""
    y = x / token[:, :, None] / channel[:, None, :]
    along = 1 if kind == KEY else 2
    low, high = y.min(axis=along, keepdims=True), y.max(axis=along, keepdims=True)
    step = np.maximum((high - low) / LEVELS[kind], 1e-10)
    codes = np.clip(np.rint((y - low) / step), 0, LEVELS[kind]).astype(np.uint8)  # halves to even
    return codes, step.squeeze(along), low.squeeze(along)


def bits16(x):
    return np.asarray(x, np.float64).astype(np.float16).view(np.uint8).reshape(len(x), -1)


def records(k, v):
    """Float16-valued planes k, v [planes][T][dim], not rotated -> records [planes][bytes]."""
    n, _, dim = k.shape
    x = rotated_rows(k)
    token, channel = balance(x, KEY)
    codes, step, low = quantize(x, token, channel, KEY)
    q = codes.transpose(0, 2, 1).reshape(n, -1, 2)  # a channel's codes of all tokens are contiguous
    parts = [q[..., 0] | q[..., 1] << 4, bits16(step * channel), bits16(low * channel), bits16(token)]
    x = rotated_rows(v)
    token, channel = balance(x, VALUE)
    codes, step, low = quantize(x, token, channel, VALUE)
    q = codes.reshape(n, -1, 4)  # a token's codes of all channels are contiguous
    parts += [q[..., 0] | q[..., 1] << 2 | q[..., 2] << 4 | q[..., 3] << 6, bits16(channel), bits16(step * token), bits16(low * token)]
    used, size = record_bytes(dim)
    out = np.concatenate(parts + [np.zeros((n, size - used), np.uint8)], axis=1)
    assert out.shape == (n, size)
    return out


def fields(r, dim):
    """Records [n][bytes] -> codes [n][T][dim] and float16 parameters, by name."""
    r = np.ascontiguousarray(r)
    n, at, out = len(r), 0, {}

    def take(count):
        nonlocal at
        at += count
        return r[:, at - count : at]

    def halves(count):
        return np.ascontiguousarray(take(2 * count)).view(np.float16).astype(np.float64)

    b = take(64 * dim).reshape(n, dim, T // 2)
    out["k_codes"] = np.stack([b & 15, b >> 4], axis=-1).reshape(n, dim, T).transpose(0, 2, 1)
    out["k_step"], out["k_low"], out["k_token"] = halves(dim), halves(dim), halves(T)
    b = take(32 * dim).reshape(n, T, dim // 4)
    out["v_codes"] = np.stack([b >> s & 3 for s in (0, 2, 4, 6)], axis=-1).reshape(n, T, dim)
    out["v_channel"], out["v_step"], out["v_low"] = halves(dim), halves(T), halves(T)
    return out


def stored_keys(r, dim):
    """The keys of records, still rotated, [n][T][dim]."""
    f = fields(r, dim)
    return (f["k_codes"] * f["k_step"][:, None, :] + f["k_low"][:, None, :]) * f["k_token"][:, :, None]


def stored_values(r, dim):
    f = fields(r, dim)
    return (f["v_codes"] * f["v_step"][:, :, None] + f["v_low"][:, :, None]) * f["v_channel"][:, None, :]


def halves(x):
    return x.view(np.float16).astype(np.float64)


def encode(p, t):
    n, heads, dim = p["tiles"], p["kv_heads"], p["dim"]
    planes = [halves(t[x]).transpose(0, 2, 1, 3).reshape(-1, T, dim) for x in ("k", "v")]
    return {"records": records(*planes).reshape(n, heads, -1)}


def decode(p, t):
    n, heads, dim = p["tiles"], p["kv_heads"], p["dim"]
    r = t["records"].reshape(n * heads, -1)
    return {name: rotate(rows(r, dim)).reshape(n, heads, T, dim).transpose(0, 2, 1, 3)
            for name, rows in (("k", stored_keys), ("v", stored_values))}  # fmt: skip


def batches(p):
    """The tokens of a call by the tile their own position is in: (tokens, their positions)."""
    position = p["n"] - p["m"] + np.arange(p["m"])
    for tile in np.unique(position // T):
        tokens = np.flatnonzero(position // T == tile)
        yield tokens, position[tokens]


def first_seen(position, window):
    return np.maximum(0, position - window + 1) if window else np.zeros_like(position)


def is_sealed(j, position):
    """Whether a token at `position` reads position j from a record."""
    return (j // T > 0) & (j // T < position // T)


def plain_row(j, ring):
    """The row of the plain part that holds position j."""
    return np.where(j < T, j, T + (j - T) % ring)


def heads(p, t):
    """For each query head and the tokens of a tile: tokens, head, queries, keys, values, weights."""
    dim, group = p["dim"], p["heads"] // p["kv_heads"]
    for tokens, position in batches(p):
        first = first_seen(position, p["window"])
        j = np.arange(first[0], position[-1] + 1)
        sealed = is_sealed(j, position[0])  # the same for all of these tokens
        visible = (j >= first[:, None]) & (j <= position[:, None])
        for g in range(p["kv_heads"]):
            kv = []
            for name, rows in (("k", stored_keys), ("v", stored_values)):
                x = np.empty((len(j), dim))
                x[~sealed] = halves(t[name][plain_row(j[~sealed], p["ring"]), g])
                if sealed.any():
                    at = j[sealed]
                    lo, hi = at[0] // T - 1, at[-1] // T
                    x[sealed] = rotate(rows(t["records"][lo:hi, g], dim).reshape(-1, dim)[at - T * (lo + 1)])
                kv.append(x)
            for h in range(g * group, (g + 1) * group):
                q = t["q"][tokens, h].astype(np.float64)
                s = np.where(visible, p["scale"] * (q @ kv[0].T), -np.inf)
                w = np.exp(s - s.max(axis=1, keepdims=True))
                yield tokens, h, q, *kv, w / w.sum(axis=1, keepdims=True)


def attend(p, t):
    y = np.zeros((p["m"], p["heads"], p["dim"]))
    for tokens, h, q, k, v, w in heads(p, t):
        y[tokens, h] = w @ v
    return {"y": y}


def steepness(p, t):
    """[token][head]: |scale| * sum over c of |q[c] * k[j][c]|, averaged over the positions j by their weights."""
    a = np.zeros((p["m"], p["heads"]))
    for tokens, h, q, k, v, w in heads(p, t):
        a[tokens, h] = abs(p["scale"]) * (w * (abs(q) @ abs(k).T)).sum(axis=1)
    return a


OPS = {"encode": encode, "decode": decode, "attend": attend}
