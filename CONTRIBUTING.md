# Contributing

How to get an implementation or a primitive into this repository, from the idea to the pull request.
It is written so that an agent can follow it for its user; people follow the same steps.

## Before you write anything

1. **Have your user's word** that they want this published. This repository is public. Pushing a
   branch or opening a pull request puts the code, and their name, in public for good.
2. **Establish who may license the code.** Do this first; nothing else matters if it fails.
   - Your user wrote it, or you wrote it for them: they choose the licence. Ask; do not pick one.
     If it was made at work, ask whether their employer allows it.
   - It comes from another project: that project's licence decides. Find it at the exact commit, and
     check that it lets the code be redistributed. Keep its notices.
   - You ported or translated it, or wrote it with another project's kernel open: treat it as coming
     from that project.
   - You cannot tell: do not contribute it.
   - Changes outside `impl/` are published under the repository's MIT licence. Your user must agree to
     that too.
3. **Look for overlap:** `./lbb list`, and the open pull requests. A second implementation is
   welcome if it is faster somewhere, runs on other hardware or is much simpler. Know which.
4. **Look for private material:** host names, paths, user names, keys, internal model names, and
   comments about unpublished work. Search the files *and* the commits you are about to push.

## Make the change

1. Fork, and branch from an up-to-date `main`. One implementation or one primitive a branch.
2. Follow "Add an implementation" or "Add a primitive" below.
3. Leave the shared files alone unless the pull request is about them: `SPEC.md`, `reference.py`,
   `cases.py`, `vectors.json`, `harness/`. **Never loosen a bound, drop a case or change the
   reference to make an implementation pass.** If you think one of them is wrong, open an issue or a
   separate pull request with the evidence.
4. Do not change someone else's implementation to suit your hardware. Add your own beside it, or
   offer them a fix in its own pull request.

## Add an implementation

1. Make `primitives/<primitive>/impl/<backend>-<something>/`. The easiest start is a copy of an
   existing one for the same back end.
2. Put your kernels in, in the shape that suits them. They must build without anything from outside
   the directory, take plain pointers and sizes, and read no environment variables. Prefer to let
   the caller bring scratch memory.
3. Write `binding.cpp`, which connects them to the harness through `harness/plugin.h`, and a
   `CMakeLists.txt` that calls `lbb_implementation(...)`. For ROCm, Vulkan and Metal the root
   `CMakeLists.txt` also has `lbb_rocm`, `lbb_vulkan_shader` and `lbb_metal_library`, and
   `harness/vulkan.h` and `harness/metal.h` do the device work of a binding. The Sinkhorn
   implementations show each of them.
4. Refuse what you do not support: throw `lbb::Unsupported` from `lbb_open`, or
   `lbb::Unavailable` when the machine lacks the hardware. Never run an approximation instead,
   unless the operation is marked as lossy (below). For one that runs on two GPUs at once, see
   [Two GPUs](#two-gpus).
5. Fill in `impl.json` and add the licence text.
6. Run `./lbb check`, `./lbb test <primitive>/<name>` and `python3 -m unittest discover tests`.
7. Record a benchmark of the final code: `./lbb bench <primitive>/<name> --save <hardware>`. Name the
   hardware (`rtx-pro-6000`), not your machine.
8. Add it to the table in `README.md`.

### `impl.json`

| Field | |
|---|---|
| `name` | the directory's name |
| `summary` | one line: how it works and what it is good at |
| `backend` | `cpu`, `cuda`, `rocm`, `vulkan` or `metal` |
| `requires` | hardware and software it needs |
| `authors` | list of names |
| `license` | [SPDX](https://spdx.org/licenses/) identifier |
| `license_file` | the full text, in the same directory |
| `origin` | where the code comes from: "written for this repository", or project, file, commit and licence, and what you changed |
| `devices` | how many GPUs one case runs on: 1, which is what it means if absent, or [2](#two-gpus) |
| `ops` | the operations it has, each with its limits (`min`, `max`, `multiple_of`, `values`) by parameter |

The harness holds you to the limits both ways: a case inside them must run and be right, and a
case outside them must be refused.

### Lossy implementations

An implementation that is faster because it rounds more than the primitive allows can be included, if it says so. It never
counts as passing. Prefer an operation of its own if the rounding can be specified exactly, as `experts_quant` of
`moe-experts` is: then it can be tested properly. Otherwise add to `impl.json`

```json
"lossy": {"<operation>": {"why": "what is rounded", "limit": {"<output>": 0.1}, "median_limit": 0.035}}
```

- `limit` is the largest error of any token and `median_limit` that of a case's median token. Take both from measurement on all
  test cases, with a small margin. Beyond them, or with a NaN, the test fails.
- These limits are wide, and catch only gross faults. Prove the kernel another way as well, such as bit for bit against the
  program it comes from, and say in the pull request how.
- If the rounding makes the result useless for some inputs that the primitive must stand, say for which: `"except": {"<parameter>": "why"}`
  beside the limits. Test cases with that parameter are still run and their errors shown, but held to no limit. Say so in SPEC.md too.
- `./lbb check` rejects the mark if a limit is within the primitive's bound, and `./lbb test` if every case is.
- `summary` begins with "LOSSY", and so does the header, which says what is rounded. Add it to the table of lossy
  implementations in the README.

### Two GPUs

An implementation whose cases run on two GPUs at once has `"devices": 2` in `impl.json`, and its binding exports
`lbb_open_devices` (see `harness/plugin.h`) instead of `lbb_open`. The other functions are the same.

- One call of `lbb_run` drives both cards and returns once **both** have finished, so a time is that of the slower one.
- Throw `lbb::Unavailable` if a card is missing or the two cannot reach each other's memory. Do not go through
  host memory instead. `./lbb test` then prints "NOT RUN", which is not a pass, and nothing is timed.
- A wait for the other card needs a time limit, and running into it must be an error, never a result.
- The harness opens cards 0 and 1, or those of `--device A,B`. A recorded benchmark names both cards and the link between them.
- The automatic checks have no GPU, let alone two: the results in the pull request are all there is. Races do not show in every run.
  Repeat many exchanges with changing sizes and with either card late, and break the synchronisation on purpose to see the tests catch it.

### Code from elsewhere

Say so in `origin`, keep its copyright notices, and only bring code whose licence allows it. If you
ported or adapted something, that counts. An implementation without a licence is not accepted.

Everything outside `impl/` is under the [MIT licence](LICENSES/MIT.txt), and so is what you add there.
If a reference cannot do without data from another project (a format's tables), put that data into a file
of its own with the project's full notice at the top, and list it in the README under "Licences". Its
licence must be as permissive as MIT.

## Add a primitive

Copy the layout of [`primitives/sinkhorn`](primitives/sinkhorn).

- **`SPEC.md`** leaves nothing to guess: shapes, layouts, where each epsilon goes, what is changed
  in place, and where published models differ (as a parameter, not a second primitive).
- **`reference.py`** is float64 numpy that reads like the formulas. Check it against something
  written independently, such as the model's published code, and say in the pull request what.
- **`cases.py`** covers the smallest sizes, sizes that are not a multiple of a vector, and the
  sizes real models use. The inputs should include the numerically hard case.
- **Element types:** float32, int32, uint8, int8, uint16 (also for float16 and bfloat16 bits) and
  int64. Floats are compared by relative L2 error of the worst token, integers exactly. If an
  operation has more than one right answer, define `errors(op, params, inputs, got, want)` in
  `cases.py`. `BENCH_PARAMS` there names the parameters that tell benchmark cases apart.
- **Bounds** come from measurement, with a small margin. They belong to the primitive: an
  implementation cannot loosen them. One that misses them on purpose is marked as [lossy](#lossy-implementations).
- Bring at least one implementation. Two are better: they show whether the interface is general.

Keep to a single operation, or a few that are only fast when fused.

## Check it

```
./lbb check
python3 -m unittest discover tests
cmake -B build -G Ninja && cmake --build build
./lbb test                              # everything your machine can run
```

- **Your implementation must have run and passed.** Exit status 2, "SKIPPED", "NOT RUN" and "not built" mean it
  was not tested. A lossy one ends with status 3 instead. If you do not have the hardware, say so in the pull request; do not open it as
  ready.
- **Show that the test can fail.** Break your kernel (drop an iteration, skip the last token), see
  `./lbb test` report it, and put it back.
- **Build the kernel files alone,** copied to an empty directory, to prove they need nothing else.
- Record a benchmark of the final code on idle hardware and commit it:
  `./lbb bench <primitive>/<name> --save <hardware>`.

## Open the pull request

Show your user the final diff and the description, and push only once they agree. The template asks
for:

- **What it is,** and where it is better than what is here, with numbers.
- **Licence and origin:** the licence, who holds the copyright, where the code came from with a link
  to the exact commit, and what you did to check. If a reviewer cannot open the origin, say so.
- **Results:** the output of `./lbb test` and `./lbb bench`, with the hardware.
- **What you did not test.**
- **That an agent wrote it,** if one did, and which person answers for it.

Paste output as it was printed. Never write a number you did not measure.

## After it is open

- Every automatic check has to pass. They run on a CPU-only machine, so GPU results rest on yours
  and a reviewer's.
- Answer review comments with a change or a reason. Check that a suggestion is right before you
  apply it, and run the tests again afterwards.
- If the kernels change, record the benchmark again: `./lbb results` marks the old one as stale.
- Do not merge it yourself, and do not close other people's work.
