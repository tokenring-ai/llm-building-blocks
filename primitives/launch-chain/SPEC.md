# A chain of launches

What does it cost to start a kernel on a GPU after another whose output it reads? One token of a large mixture-of-experts model can
take over a thousand launches, most of them short, so the time between two kernels counts like that of a kernel.

This primitive is as small as a kernel can be that still shows a mistake. [`reference.py`](reference.py) is the same thing as code and
decides any disagreement.

## `chain`

| | Shape | Type | |
|---|---|---|---|
| `x` | `[n]`, `n = 32 * groups` | int32 | input, not changed |
| `y` | `[n]` | int32 | output |

Parameters: `groups`, the workgroups of a launch, of 32 lanes each; `launches`, how many follow each other.

```
v = x
repeat `launches` times:  v[i] = v[(97 * i + 32) mod n] + 1  for all i at once
y = v
```

- **Every repetition is a launch of its own.** Doing several in one launch, or on the CPU, gives the right numbers and misses the point.
- Two buffers take turns, so each launch overwrites what the one before the last wrote.
- `x` is below 2^30, and nothing overflows.
- Integers: every one has to be right.

From two groups on, an element comes from what another group wrote, usually on another core. A launch that starts too early, or a core that still has the
old line in its cache, gives a wrong number, and the steps after it carry it along. With the flush of L0 and L1 taken out of `rocm-direct`,
a chain of 200 launches got every number wrong, with 64 groups as with 1,024.

## Implementations

`rocm-hip` launches on a stream in the ordinary way. `rocm-direct` uses no library of ROCm to launch: it gets a queue from the Linux driver through
`/dev/kfd` and writes the GPU's own packets. HIP drops the instruction caches as well at each launch, which `rocm-direct` does only
after the CPU may have written something.

Radeon 8060S, microseconds for each launch, from chains of 1,000:

| | 1 group | 40 groups | 640 groups |
|---|--:|--:|--:|
| `rocm-hip` | 1.95 | 1.98 | 2.50 |
| `rocm-direct` | 0.64 | 0.67 | 1.20 |

**Using `rocm-direct` in an engine.** Copy `amd_direct.h`, `amd_direct.cpp` and the licence.

- It works on memory from HIP and beside HIP's queues, so an engine can keep ROCm for everything but its launches. Start HIP first
  (`hipInit(0)`): a process has one address space on a GPU, and ROCm cannot join one that something else made.
- Nothing orders its launches with those on HIP's streams. Wait for one before you go on with the other.
- Kernels are compiled by clang alone: no device library, no HIP header, no scratch memory, no LDS. What it cannot start it refuses.
  [`moe-experts/rocm-one-launch-direct`](../moe-experts/impl/rocm-one-launch-direct) is a real kernel done this way.
- It runs on integrated GPUs with gfx11, and has been tested on gfx1151 with Linux 6.12 only. The packets are not a stable interface: another
  generation of GPUs needs others.
- **A kernel that never ends hangs the GPU, and the driver resets it for all programs.** So can a read of memory that is not mapped.
  HIP has the same trouble, but here a mistake in the packets can do it as well. Try new code on a machine where nothing else uses the GPU.
