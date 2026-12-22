# llm-building-blocks

Building blocks for LLMs - a repo full of performance-tested algorithms.

Fast implementations of the pieces LLM inference is made of (attention variants, recurrences,
residuals, matrix kernels, number formats), written by different people, tested against the same
reference and timed the same way. Take the one that suits your hardware into your own engine.

**Agents:** start with [AGENTS.md](AGENTS.md) to find and check a kernel, or
[CONTRIBUTING.md](CONTRIBUTING.md) to contribute one.

This is not an inference engine: no model loaders, no full layers, no scheduler.

## What is here

| Primitive | Operations | Implementations |
|---|---|---|
| [Sinkhorn residual](primitives/sinkhorn/SPEC.md) (mHC) | `split`, `pre`, `post` | [`cpu-avx512`](primitives/sinkhorn/impl/cpu-avx512), [`cuda-tr-infer`](primitives/sinkhorn/impl/cuda-tr-infer) |

For example, one `pre` call (four streams of 4,096 values, mixed into a layer's input):

| Tokens | `cuda-tr-infer`, RTX PRO 6000 | `cpu-avx512`, one thread of a Xeon Max 9470 |
|---|---|---|
| 1 | 13.4 µs | 37.2 µs |
| 16 | 17.9 µs | 625 µs |
| 256 | 116 µs | 8,279 µs |

`./lbb results` prints everything recorded.

Each primitive is a directory:

```
primitives/<primitive>/
  SPEC.md          formulas, shapes, layouts
  reference.py     the same in plain float64 numpy; decides what is correct
  cases.py         test cases, benchmark cases, accuracy bounds
  vectors.json     a few stored results that keep the reference from drifting
  impl/<name>/     one implementation: kernels, binding.cpp, impl.json, licence text
  results/         recorded benchmarks
```

## Use an implementation

1. Check that the spec is what your model does; small differences between models are common.
2. Read the implementation's licence and its `origin` in `impl.json`.
3. Test it on your hardware.
4. Copy its kernel files and its licence text. They do not include anything else from this
   repository; `binding.cpp` is only there for the test harness.

## Test and time

Needs Python 3 with numpy, CMake 3.24 or later, Ninja, and a C++17 compiler. CUDA implementations
are built when `nvcc` is found.

```
cmake -B build -G Ninja && cmake --build build
./lbb list                              # implementations, licences and limits
./lbb test  sinkhorn                    # against the reference
./lbb bench sinkhorn/cuda-tr-infer      # test, then time
./lbb results sinkhorn                  # recorded times side by side
```

Times are for back-to-back calls with the inputs already in place: the median of 21 batches of at
least 20 ms. An implementation that fails its tests is not timed.

- On a GPU, calls of a few microseconds are often limited by how fast the CPU can launch them, not by
  the kernel.
- CPU implementations run on as many threads as they start themselves. Pin them (`numactl`,
  `taskset`) for steady numbers.

## Contributing

A new implementation of a primitive that is already here is as welcome as a new primitive: the
fastest kernel for one token is rarely the fastest for 256. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licences

- **Each implementation has its own licence**, named in its `impl.json` with the full text beside it.
  It covers that implementation's directory, and implementations may differ.
- **Everything else is under the [MIT licence](LICENSES/MIT.txt):** the specs, references, cases,
  recorded results, harness, tests and documentation.
