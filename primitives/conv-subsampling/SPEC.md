# Masked 2D convolution of an audio encoder's input

Audio encoders shorten a spectrogram before their first layer: a few 2D convolutions with a stride of 2, over time (frames) and frequency (bins).
The batch holds clips of different lengths, so the frames past a clip's end are masked before each convolution and after it. This is one such
convolution with its masks and its ReLU, as all of them are launched together.

[`reference.py`](reference.py) is this file as code, in float64, and decides any disagreement.

**How it differs from [`scaled-convolution`](../scaled-convolution/SPEC.md) and [`conformer-convolution`](../conformer-convolution/SPEC.md):** those are depthwise, over time only, and keep
the number of rows. This one is over two dimensions, has strides, and may mix all channels.

## Shapes

Row-major and contiguous, all float32. One clip.

| Tensor | Shape | |
|---|---|---|
| `x` | `[in][frames][bins]` | input |
| `weight` | `[out][in][kernel][kernel]`, or `[out][1][kernel][kernel]` if `depthwise` | the third index goes along frames, the last along bins |
| `bias` | `[out]` | zeros if the model has none |
| `y` | `[out][frames'][bins']` | output; not the same memory as an input |

| Parameter | |
|---|---|
| `in`, `out` | channels |
| `frames`, `bins` | of the input |
| `valid` | how many frames of the input count, 1 to `frames`; the rest is padding |
| `kernel`, `stride` | the same in both dimensions |
| `pad`, `pad_end` | zeros before the first and after the last frame, and the same for bins |
| `depthwise` | 1: each channel for itself, `out = in` |
| `relu` | 1: with a ReLU at the end |

The parameters `positive` and `cancel` only shape the test data.

## Operation

### `convolve`: `x, weight, bias` -> `y`

```
length(size) = (size + pad + pad_end - kernel) / stride + 1, rounded down, but at least 0
frames' = length(frames)     bins' = length(bins)     valid' = min(frames', length(valid))

y[o][t][f] = bias[o] + sum over i < in, a < kernel, b < kernel of
             weight[o][i][a][b] * x[i][stride * t + a - pad][stride * f + b - pad]        for t < valid'; if depthwise, only i = o
y[o][t][f] = max(y[o][t][f], 0)                                                           if relu
y[o][t][f] = 0                                                                            for t >= valid'
```

- **What lies outside counts as zero**: bins outside of `0 .. bins - 1`, frames before 0 and **frames from `valid` on**, whatever `x` holds there. In the tests that
  is 1e15.
- `valid'` is the `valid` of the next convolution.

## How models differ

NeMo's `dw_striding`, which FastConformer and Parakeet use, makes one row of 8 frames with five convolutions:

| | `in -> out` | `kernel`, `stride` | |
|---|---|---|---|
| 1 | `1 -> channels` | 3, 2 | ReLU |
| 2, 4 | `channels`, depthwise | 3, 2 | |
| 3, 5 | `channels -> channels` | 1, 1 | ReLU |

- **Padding** is `pad = pad_end = 1` for the kernels of 3, and in causal models `pad = kernel - 1`, `pad_end = stride - 1`. Kernels of 1 have none.
- **Older encoders** (`striding`) have ordinary convolutions with a stride of 2 throughout, each with a ReLU.
- Afterwards the models write the channels and bins of a frame into one row and project it to the encoder's width. That is not here: `y` has the
  channels first, so it needs a transposition.
- **The order of the first input**: spectrograms are often stored `[bins][frames]`. Here frames come first.

## Accuracy

`|got - want|` in L2 norm over the bins of a channel in a frame, relative to the same norm of `|bias| + sum |weight| |x|`, the sizes of the terms: their sum may
cancel. The bound and where it comes from are in [`cases.py`](cases.py).

## Sources

Compared in float64: the layers of `dw_striding` in `MaskedConvSequential` of NVIDIA NeMo at `ddcb2d6935045a556329f1afa653b8d918c36479` (v2.5.0), ordinary and with
`CausalConv2D`, and the subsampling of the Parakeet encoder of Hugging Face Transformers at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6` (both Apache-2.0; no code was taken): five
convolutions one after the other agree to 6e-16. Other kernels, strides and paddings were compared with PyTorch's `conv2d`.
