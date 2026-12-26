# Sum over two GPUs

Two GPUs each hold a partial result of the same tensor, and both need the sum. An engine that splits a layer's matrices
over two cards does this about twice a layer: one row of the hidden size for each new token, megabytes for a prompt.
It is the all-reduce of two ranks.

Implementations run on **two GPUs that can reach each other's memory**. The harness opens them as a pair (`--device 0,1`).

## Operation

### `sum`: `len, x` -> `y`

One case makes `rounds` exchanges, one after another. Exchange `r` has `len[r]` values, at least 1. The values of all exchanges
lie one after another without gaps, `total = sum of len`, so a message begins at any multiple of 4 bytes.

| Tensor | Type | Shape | |
|---|---|---|---|
| `len` | int32 | `[rounds]` | values of each exchange |
| `x` | float32 | `[2][total]` | `x[c]` lies on card `c`: its partial results |
| `y` | float32 | `[2][total]` | `y[c]` lies on card `c`: the sum |

```
y[0][i] = y[1][i] = float32(x[0][i] + x[1][i])
```

rounded once, to nearest, ties to even. Subnormal numbers are kept, a sum beyond float32's range is infinite, and inputs are finite.

| Parameter | |
|---|---|
| `n` | the largest `len` |
| `rounds` | the number of exchanges |
| `mixed` | 1: every exchange has another length, from 1 to `n`. 0: all have `n` |
| `wild` | 1: values of every exponent, that cancel, tie or overflow. 0: ordinary ones |
| `in_place` | 1: `y[c]` is the memory of `x[c]`. The harness then copies `x` there first, in the same stream |
| `far` | 1: `x[c]` lies in pinned host memory, which card `c` reads by itself. So slow an input shows a card that tells the other too early that its data is ready |
| `wait` | 1: the caller waits for both cards after each exchange. 0: it queues all of them and waits once |

## What an implementation has to keep

- **Order.** Each card has a stream of work. The exchange reads `x[c]` after everything queued before it on card `c`, and
  work queued after it on card `c` may read `y[c]` and overwrite `x[c]`. The caller does not have to wait in between.
- **No old data.** A card that waits for the other in a kernel gives up after a time limit, and the caller gets an error.
  It never gets a sum of what happened to lie in the buffer.
- **No other way.** Without direct access to each other's memory the pair is refused.

## Accuracy

A float32 sum of two values has one right answer, so the bound is **zero differing elements**, bit for bit, on each card.
The error that the tests print is the number of elements that differ. This also makes the two cards agree with each other,
on which an engine relies: they go on to take decisions, such as the next token, from these numbers.

## Time

From the call until both cards have finished. Queued exchanges (`wait = 0`) overlap their launches with their work, and an engine whose
layers run as one queue sees that time. With `wait = 1` a time includes the launch and the wait, as in an engine that needs the result on the CPU.
Both depend on the link between the cards, which recorded results name.
An exchange by the driver's copies has two time levels on some machines: the recorded pair took about 14 or about 23 us for the same
8 KiB to 64 KiB in different runs, and a bare copy changed with it.
