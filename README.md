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
| [Block-quantized matrix product](primitives/quantized-matmul/SPEC.md) (GGUF Q8_0, Q4_0 to Q5_1, Q2_K to Q6_K, and the IQ formats of 1 to 4 bits) | `mul`, `mul_q8`, `mul_q8x1`, `mul_q8x2`, `mul_f16` | [`cpu-avx512`](primitives/quantized-matmul/impl/cpu-avx512), [`cpu-avx512-tables`](primitives/quantized-matmul/impl/cpu-avx512-tables), [`cpu-amx`](primitives/quantized-matmul/impl/cpu-amx) (`Q8_0`, `mul_q8`), [`cpu-vnni-rows`](primitives/quantized-matmul/impl/cpu-vnni-rows), [`cpu-neon`](primitives/quantized-matmul/impl/cpu-neon), [`cuda-tensor-core`](primitives/quantized-matmul/impl/cuda-tensor-core), [`cuda-tables`](primitives/quantized-matmul/impl/cuda-tables), [`cuda-rows`](primitives/quantized-matmul/impl/cuda-rows), [`cuda-codes`](primitives/quantized-matmul/impl/cuda-codes), [`cuda-strata`](primitives/quantized-matmul/impl/cuda-strata) (`Q8_0`, `mul_q8`), [`cuda-slender`](primitives/quantized-matmul/impl/cuda-slender) (`Q8_0`, `Q4_K` to `Q6_K`; `mul_q8`, `mul_q8x1`), [`cuda-tcgen05`](primitives/quantized-matmul/impl/cuda-tcgen05) (`mul_f16` on NVIDIA Thor), [`rocm-wmma`](primitives/quantized-matmul/impl/rocm-wmma), [`rocm-tables`](primitives/quantized-matmul/impl/rocm-tables), [`rocm-slender`](primitives/quantized-matmul/impl/rocm-slender) (`Q4_K` to `Q6_K`, `mul_q8x1`), [`vulkan-cooperative`](primitives/quantized-matmul/impl/vulkan-cooperative), [`vulkan-tables`](primitives/quantized-matmul/impl/vulkan-tables), [`metal-tensor-ops`](primitives/quantized-matmul/impl/metal-tensor-ops), [`metal-tables`](primitives/quantized-matmul/impl/metal-tables) |
| [Compressed attention](primitives/compressed-attention/SPEC.md) (DeepSeek-V4 and V4.1: a window and pooled blocks; float32, float16, bfloat16, Q8_0) | `pool`, `candidates`, `score_bf16`, `attend`, `attend_bf16` | [`cpu-tr-infer`](primitives/compressed-attention/impl/cpu-tr-infer) (not the `_bf16` ones), [`cuda-tr-infer`](primitives/compressed-attention/impl/cuda-tr-infer), [`rocm-wmma`](primitives/compressed-attention/impl/rocm-wmma), [`vulkan-tr-infer`](primitives/compressed-attention/impl/vulkan-tr-infer), [`metal-tensor-ops`](primitives/compressed-attention/impl/metal-tensor-ops) |
| [Attention of a vision encoder](primitives/encoder-attention/SPEC.md) (rotary positions in two dimensions; no causal mask, but windows and padding) | `rotate`, `attend` | [`cpu-tr-infer`](primitives/encoder-attention/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/encoder-attention/impl/cuda-tr-infer), [`rocm-wmma`](primitives/encoder-attention/impl/rocm-wmma), [`vulkan-cooperative`](primitives/encoder-attention/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/encoder-attention/impl/metal-tensor-ops) |
| [Attention with Transformer-XL's relative positions](primitives/transformer-xl-attention/SPEC.md) (Conformer audio encoders: FastConformer, Parakeet; padding) | `attend` | [`cpu-tr-infer`](primitives/transformer-xl-attention/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/transformer-xl-attention/impl/cuda-tr-infer), [`rocm-wmma`](primitives/transformer-xl-attention/impl/rocm-wmma), [`vulkan-cooperative`](primitives/transformer-xl-attention/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/transformer-xl-attention/impl/metal-tensor-ops) |
| [Gate and convolution of a Conformer layer](primitives/conformer-convolution/SPEC.md) (depthwise over time, with batch norm and SiLU) | `gate`, `convolve` | [`cpu-tr-infer`](primitives/conformer-convolution/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/conformer-convolution/impl/cuda-tr-infer), [`rocm-window`](primitives/conformer-convolution/impl/rocm-window), [`vulkan-window`](primitives/conformer-convolution/impl/vulkan-window), [`metal-tr-infer`](primitives/conformer-convolution/impl/metal-tr-infer) |
| [Masked 2D convolution of an audio encoder's input](primitives/conv-subsampling/SPEC.md) (ordinary, depthwise or 1 x 1; strides, padding, ReLU) | `convolve` | [`cpu-tr-infer`](primitives/conv-subsampling/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/conv-subsampling/impl/cuda-tr-infer), [`rocm-scalar`](primitives/conv-subsampling/impl/rocm-scalar), [`vulkan-scalar`](primitives/conv-subsampling/impl/vulkan-scalar), [`metal-tr-infer`](primitives/conv-subsampling/impl/metal-tr-infer) |
| [EXL3 matrix product](primitives/exl3-matmul/SPEC.md) (trellis codes of 1 to 8 bits; also a layer of experts) | `mul`, `mul_f16`, `decode`, `rows_first`, `experts`, `experts_f16` | [`cpu-tr-infer`](primitives/exl3-matmul/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/exl3-matmul/impl/cuda-tr-infer), [`cuda-slender`](primitives/exl3-matmul/impl/cuda-slender) (`experts`, `experts_f16`), [`rocm-wmma`](primitives/exl3-matmul/impl/rocm-wmma), [`rocm-slender`](primitives/exl3-matmul/impl/rocm-slender) (`experts_f16`), [`vulkan-tr-infer`](primitives/exl3-matmul/impl/vulkan-tr-infer), [`metal-tensor-ops`](primitives/exl3-matmul/impl/metal-tensor-ops) |
| [Gyro matrix product](primitives/gyro-matmul/SPEC.md) (trellis codes `TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6`, `TQP7`) | `decode`, `mul`, `mul_f16`, `mul_q8`, `mul_q8x1` | [`cpu-strata`](primitives/gyro-matmul/impl/cpu-strata), [`cuda-strata`](primitives/gyro-matmul/impl/cuda-strata), [`rocm-strata`](primitives/gyro-matmul/impl/rocm-strata), [`metal-strata`](primitives/gyro-matmul/impl/metal-strata) |
| [Attention residuals](primitives/attention-residuals/SPEC.md) (a layer's input read from earlier blocks' states; Kimi K3, Inkling 2) | `read`, `read_norm`, `merge_bf16` | [`cpu-tr-infer`](primitives/attention-residuals/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/attention-residuals/impl/cuda-tr-infer), [`rocm-wmma`](primitives/attention-residuals/impl/rocm-wmma), [`vulkan-cooperative`](primitives/attention-residuals/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/attention-residuals/impl/metal-tensor-ops) |
| [The input of attention](primitives/attention-input/SPEC.md) (norm, projections to queries, keys and values, norms of heads, rotary positions; bfloat16, Q8_0, Q4_K, NVFP4) | `prepare` | [`cpu-amx`](primitives/attention-input/impl/cpu-amx), [`cuda-tensor-core`](primitives/attention-input/impl/cuda-tensor-core) |
| [Attention over a key/value cache](primitives/kv-attention/SPEC.md) (grouped queries, sliding window; float32, float16, bfloat16, Q8_0) | `attend` | [`cpu-avx512`](primitives/kv-attention/impl/cpu-avx512), [`cpu-neon`](primitives/kv-attention/impl/cpu-neon), [`cuda-tensor-core`](primitives/kv-attention/impl/cuda-tensor-core), [`cuda-walk`](primitives/kv-attention/impl/cuda-walk), [`cuda-tcgen05`](primitives/kv-attention/impl/cuda-tcgen05) (NVIDIA Thor), [`cuda-tcgen05-lossy`](primitives/kv-attention/impl/cuda-tcgen05-lossy) (NVIDIA Thor; lossy, below), [`rocm-wmma`](primitives/kv-attention/impl/rocm-wmma), [`vulkan-cooperative`](primitives/kv-attention/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/kv-attention/impl/metal-tensor-ops) |
| [Matrix product with float weights](primitives/dense-matmul/SPEC.md) (bfloat16, float16, float32) | `mul`, `mul_bf16`, `mul_bf16x2` | [`cpu-tr-infer`](primitives/dense-matmul/impl/cpu-tr-infer), [`cpu-neon`](primitives/dense-matmul/impl/cpu-neon), [`cuda-tr-infer`](primitives/dense-matmul/impl/cuda-tr-infer), [`cuda-tcgen05`](primitives/dense-matmul/impl/cuda-tcgen05) (NVIDIA Thor), [`rocm-wmma`](primitives/dense-matmul/impl/rocm-wmma), [`vulkan-tr-infer`](primitives/dense-matmul/impl/vulkan-tr-infer) (not `mul_bf16x2`), [`metal-tensor-ops`](primitives/dense-matmul/impl/metal-tensor-ops) |
| [Matrix product with bitsandbytes' 4-bit weights](primitives/bnb4-matmul/SPEC.md) (NF4, FP4; double quantization) | `mul`, `decode`, `scales` | [`cpu-avx512`](primitives/bnb4-matmul/impl/cpu-avx512) |
| [Matrix product with grouped integer weights](primitives/integer-matmul/SPEC.md) (AWQ, GPTQ, compressed-tensors, MLX; 2 to 8 bits; W8A8) | `mul`, `mul_q8x1`, `mul_q8x1_offset`, `mul_q8x2`, `mul_q8x2_own`, `mul_f16`, `mul_a8` | [`cpu-tr-infer`](primitives/integer-matmul/impl/cpu-tr-infer), [`cpu-neon`](primitives/integer-matmul/impl/cpu-neon), [`cuda-tr-infer`](primitives/integer-matmul/impl/cuda-tr-infer), [`rocm-wmma`](primitives/integer-matmul/impl/rocm-wmma), [`vulkan-tr-infer`](primitives/integer-matmul/impl/vulkan-tr-infer), [`metal-tensor-ops`](primitives/integer-matmul/impl/metal-tensor-ops) (not the `mul_q8` ones) |
| [Matrix product and experts with Strata's S_K weights](primitives/strata-matmul/SPEC.md) (S1.25 to S8_K, S2_E8P; experts with rotated activations; float32 or 8-bit activations) | `mul`, `mul_a8`, `experts`, `experts_a8` | [`cpu-strata`](primitives/strata-matmul/impl/cpu-strata), [`cuda-strata`](primitives/strata-matmul/impl/cuda-strata), [`rocm-strata`](primitives/strata-matmul/impl/rocm-strata), [`metal-strata`](primitives/strata-matmul/impl/metal-strata) |
| [Attention with relative positions, a sink and a gate](primitives/relative-attention/SPEC.md) (Inkling 2: a bias by distance; float32, float16, bfloat16, Q8_0) | `prepare`, `attend` | [`cpu-tr-infer`](primitives/relative-attention/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/relative-attention/impl/cuda-tr-infer), [`rocm-wmma`](primitives/relative-attention/impl/rocm-wmma), [`vulkan-cooperative`](primitives/relative-attention/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/relative-attention/impl/metal-tensor-ops) |
| [Matrix product with small-float weights](primitives/float-quant-matmul/SPEC.md) (NVFP4, FP8, MXFP4, MXFP8) | `mul`, `mul_quant`, `mul_mxfp8`, `mul_q8x1`, `mul_q8x2_own` | [`cpu-avx512`](primitives/float-quant-matmul/impl/cpu-avx512), [`cpu-amx`](primitives/float-quant-matmul/impl/cpu-amx), [`cpu-tr-infer`](primitives/float-quant-matmul/impl/cpu-tr-infer), [`cpu-neon`](primitives/float-quant-matmul/impl/cpu-neon), [`cuda-tensor-core`](primitives/float-quant-matmul/impl/cuda-tensor-core), [`cuda-tr-infer`](primitives/float-quant-matmul/impl/cuda-tr-infer), [`cuda-tcgen05`](primitives/float-quant-matmul/impl/cuda-tcgen05) (NVIDIA Thor), [`rocm-wmma`](primitives/float-quant-matmul/impl/rocm-wmma), [`vulkan-cooperative`](primitives/float-quant-matmul/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/float-quant-matmul/impl/metal-tensor-ops) |
| [Gated DeltaNet recurrence](primitives/gated-deltanet/SPEC.md) (Qwen3-Next, Qwen3.5) | `delta` | [`cpu-avx512`](primitives/gated-deltanet/impl/cpu-avx512), [`cpu-neon`](primitives/gated-deltanet/impl/cpu-neon), [`cuda-chunked`](primitives/gated-deltanet/impl/cuda-chunked), [`cuda-strata`](primitives/gated-deltanet/impl/cuda-strata), [`cuda-tcgen05`](primitives/gated-deltanet/impl/cuda-tcgen05) (NVIDIA Thor), [`rocm-columns`](primitives/gated-deltanet/impl/rocm-columns), [`vulkan-blocked`](primitives/gated-deltanet/impl/vulkan-blocked), [`metal-simdgroup`](primitives/gated-deltanet/impl/metal-simdgroup) |
| [Gated Delta Product recurrence](primitives/gated-delta-product/SPEC.md) (Mistral Large 5) | `delta` | [`cpu-avx512`](primitives/gated-delta-product/impl/cpu-avx512), [`cpu-tr-infer`](primitives/gated-delta-product/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/gated-delta-product/impl/cuda-tr-infer), [`rocm-columns`](primitives/gated-delta-product/impl/rocm-columns), [`vulkan-blocked`](primitives/gated-delta-product/impl/vulkan-blocked), [`metal-simdgroup`](primitives/gated-delta-product/impl/metal-simdgroup) |
| [Greedy head](primitives/greedy-head/SPEC.md) (the token with the largest logit, without computing all logits; Q8_0, Q4_K, Q5_K, Q6_K, BF16) | `argmax`, `argmax_f32` | [`cpu-split`](primitives/greedy-head/impl/cpu-split) (`Q8_0`), [`cuda-split`](primitives/greedy-head/impl/cuda-split) (`Q8_0`), [`cuda-strata`](primitives/greedy-head/impl/cuda-strata), [`rocm-strata`](primitives/greedy-head/impl/rocm-strata), [`metal-strata`](primitives/greedy-head/impl/metal-strata), [`cuda-bf16-split`](primitives/greedy-head/impl/cuda-bf16-split), [`rocm-bf16-split`](primitives/greedy-head/impl/rocm-bf16-split), [`vulkan-bf16-split`](primitives/greedy-head/impl/vulkan-bf16-split), [`metal-bf16-split`](primitives/greedy-head/impl/metal-bf16-split) (`BF16`, `argmax_f32`) |
| [Greedy tokens of a drafter](primitives/draft-head/SPEC.md) (DSpark's Markov head and confidence; the first largest of a row of logits) | `markov`, `argmax` | [`cpu-fused`](primitives/draft-head/impl/cpu-fused), [`cuda-fused`](primitives/draft-head/impl/cuda-fused) |
| [Hyper-connections](primitives/hyper-connections/SPEC.md) (scalar gates of Hy4-flash, channel gates of Qwen3.8-Flash-Next) | `pre`, `norm_post`, `norm_inject`, `mix`, `post`, `post_norm_inject`, `norm_inject_bf16`, `post_norm_inject_bf16`, `mix_bf16`, `read_q8`, `post_read_q8` | [`cpu-tr-infer`](primitives/hyper-connections/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/hyper-connections/impl/cuda-tr-infer), [`rocm-fused`](primitives/hyper-connections/impl/rocm-fused), [`rocm-slender`](primitives/hyper-connections/impl/rocm-slender) (`read_q8`, `post_read_q8`), [`vulkan-fused`](primitives/hyper-connections/impl/vulkan-fused), [`metal-fused`](primitives/hyper-connections/impl/metal-fused) |
| [Input of a multi-token-prediction layer](primitives/draft-fusion/SPEC.md) (MTP: norms and projections of hidden state and embedding, 1 or more streams; DFly 2's gated form; NVFP4, bfloat16) | `fuse`, `gated` | [`cpu-fused`](primitives/draft-fusion/impl/cpu-fused), [`cuda-fused`](primitives/draft-fusion/impl/cuda-fused) |
| [Kimi Delta Attention](primitives/kda/SPEC.md) (KDA) | `scan` | [`cpu-avx512`](primitives/kda/impl/cpu-avx512), [`cuda-tr-infer`](primitives/kda/impl/cuda-tr-infer), [`rocm-columns`](primitives/kda/impl/rocm-columns), [`vulkan-blocked`](primitives/kda/impl/vulkan-blocked), [`metal-simdgroup`](primitives/kda/impl/metal-simdgroup) |
| [Multi-head latent attention](primitives/latent-attention/SPEC.md) (MLA; also over chosen positions, DSA) | `dense`, `indexed` | [`cpu-avx512`](primitives/latent-attention/impl/cpu-avx512), [`cpu-amx`](primitives/latent-attention/impl/cpu-amx), [`cuda-tensor-core`](primitives/latent-attention/impl/cuda-tensor-core), [`rocm-wmma`](primitives/latent-attention/impl/rocm-wmma), [`vulkan-cooperative`](primitives/latent-attention/impl/vulkan-cooperative), [`metal-tensor-ops`](primitives/latent-attention/impl/metal-tensor-ops) |
| [Gated feed-forward block](primitives/dense-ffn/SPEC.md) (norm, SwiGLU or GeGLU, residual; also as a shared expert; bfloat16, Q8_0, Q4_K, NVFP4) | `ffn`, `ffn_bf16` | [`cpu-fused`](primitives/dense-ffn/impl/cpu-fused), [`cuda-fused`](primitives/dense-ffn/impl/cuda-fused) |
| [Mixture-of-experts step](primitives/moe-experts/SPEC.md) (routing, experts in 10 GGUF formats, bfloat16, NVFP4, FP8, MXFP4 or grouped integers, and the whole layer in one call) | `route`, `experts`, `experts_quant`, `experts_f16`, `step`, `experts_fp4x2` | [`cpu-avx512`](primitives/moe-experts/impl/cpu-avx512), [`cpu-tr-infer`](primitives/moe-experts/impl/cpu-tr-infer), [`cpu-fused`](primitives/moe-experts/impl/cpu-fused), [`cuda-grouped`](primitives/moe-experts/impl/cuda-grouped), [`cuda-tr-infer`](primitives/moe-experts/impl/cuda-tr-infer), [`cuda-tcgen05`](primitives/moe-experts/impl/cuda-tcgen05) (`experts_quant` on NVIDIA Thor), [`cuda-strata-kq`](primitives/moe-experts/impl/cuda-strata-kq), [`cuda-strata-fp4`](primitives/moe-experts/impl/cuda-strata-fp4) (`experts`), [`cuda-fused`](primitives/moe-experts/impl/cuda-fused), [`cuda-slender`](primitives/moe-experts/impl/cuda-slender) (`experts_fp4x2`), [`rocm-grouped`](primitives/moe-experts/impl/rocm-grouped), [`rocm-slender`](primitives/moe-experts/impl/rocm-slender) (`experts_f16`, `Q8_0` and `Q4_K` to `Q6_K`), [`vulkan-grouped`](primitives/moe-experts/impl/vulkan-grouped), [`metal-grouped`](primitives/moe-experts/impl/metal-grouped) |
| [N-gram memory](primitives/ngram-memory/SPEC.md) (rows looked up by a hash of the last tokens, gated into the streams; DeepSeek-V4.1 and Hy4 Engram, Qwen3.8-Flash-Next) | `hash`, `lookup_norm`, `inject`, `inject_norm`, `inject_conv` | [`cpu-tr-infer`](primitives/ngram-memory/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/ngram-memory/impl/cuda-tr-infer), [`rocm-tr-infer`](primitives/ngram-memory/impl/rocm-tr-infer), [`vulkan-tr-infer`](primitives/ngram-memory/impl/vulkan-tr-infer), [`metal-tr-infer`](primitives/ngram-memory/impl/metal-tr-infer) |
| [Key/value cache in NVFP4](primitives/nvfp4-cache/SPEC.md) (4-bit floats with a scale for 16 channels; attention over chosen positions or all) | `encode`, `decode`, `attend` | [`cpu-avx512`](primitives/nvfp4-cache/impl/cpu-avx512), [`cuda-slender`](primitives/nvfp4-cache/impl/cuda-slender) |
| [Experts with LoRA adapters](primitives/lora/SPEC.md) (the gated experts of a mixture-of-experts layer, Q8_0 and Q4_K, with an unmerged adapter on their matrices) | `experts` | [`cpu-avx512`](primitives/lora/impl/cpu-avx512), [`cuda-grouped`](primitives/lora/impl/cuda-grouped) |
| [Quantized key/value cache](primitives/kv-cache-quant/SPEC.md) (8 and 4 bits, Hadamard rotation) | `hadamard`, `encode`, `decode` | [`cpu-avx512`](primitives/kv-cache-quant/impl/cpu-avx512), [`cuda-tr-infer`](primitives/kv-cache-quant/impl/cuda-tr-infer), [`rocm-waves`](primitives/kv-cache-quant/impl/rocm-waves), [`vulkan-blocks`](primitives/kv-cache-quant/impl/vulkan-blocks), [`metal-simdgroup`](primitives/kv-cache-quant/impl/metal-simdgroup) |
| [Per-layer embedding](primitives/per-layer-embedding/SPEC.md) (a small embedding of the token for each layer; Gemma 4) | `inputs`, `gate`, `add` | [`cpu-tr-infer`](primitives/per-layer-embedding/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/per-layer-embedding/impl/cuda-tr-infer), [`rocm-tr-infer`](primitives/per-layer-embedding/impl/rocm-tr-infer), [`vulkan-tr-infer`](primitives/per-layer-embedding/impl/vulkan-tr-infer), [`metal-tr-infer`](primitives/per-layer-embedding/impl/metal-tr-infer) |
| [Pooled latent attention](primitives/pooled-latent-attention/SPEC.md) (Hy4-flash: latent rows shared by all heads, sinks, a window or the best groups of positions; float32, float16, bfloat16, Q8_0, FP8) | `select`, `attend`, `attend_fp8` | [`cpu-tr-infer`](primitives/pooled-latent-attention/impl/cpu-tr-infer) (not `attend_fp8`), [`cuda-tr-infer`](primitives/pooled-latent-attention/impl/cuda-tr-infer), [`rocm-wmma`](primitives/pooled-latent-attention/impl/rocm-wmma), [`vulkan-tr-infer`](primitives/pooled-latent-attention/impl/vulkan-tr-infer), [`metal-tensor-ops`](primitives/pooled-latent-attention/impl/metal-tensor-ops) |
| [Qwen's sparse attention](primitives/qwen-sparse-attention/SPEC.md) (QSA: blocks chosen by an index, attention over the chosen positions) | `score`, `score_bf16`, `select`, `index`, `attend`, `attend_f16` | [`cpu-tr-infer`](primitives/qwen-sparse-attention/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/qwen-sparse-attention/impl/cuda-tr-infer), [`cuda-tcgen05`](primitives/qwen-sparse-attention/impl/cuda-tcgen05) (`attend` on NVIDIA Thor), [`cuda-slender`](primitives/qwen-sparse-attention/impl/cuda-slender) (`index`), [`cuda-walk`](primitives/qwen-sparse-attention/impl/cuda-walk) (`attend`), [`rocm-wmma`](primitives/qwen-sparse-attention/impl/rocm-wmma), [`vulkan-tr-infer`](primitives/qwen-sparse-attention/impl/vulkan-tr-infer), [`metal-tensor-ops`](primitives/qwen-sparse-attention/impl/metal-tensor-ops) (not `attend_f16`) |
| [Variance-normalised key/value cache](primitives/kvarn-cache/SPEC.md) (KVarN: 4-bit keys, 2-bit values, attention over them) | `encode`, `decode`, `attend` | [`cpu-tr-infer`](primitives/kvarn-cache/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/kvarn-cache/impl/cuda-tr-infer), [`rocm-tr-infer`](primitives/kvarn-cache/impl/rocm-tr-infer), [`vulkan-tr-infer`](primitives/kvarn-cache/impl/vulkan-tr-infer), [`metal-simdgroup`](primitives/kvarn-cache/impl/metal-simdgroup) |
| [Scaled causal convolution](primitives/scaled-convolution/SPEC.md) (Inkling 2: 2 to 8 taps, static or computed by each token) | `static`, `dynamic` | [`cpu-tr-infer`](primitives/scaled-convolution/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/scaled-convolution/impl/cuda-tr-infer), [`rocm-columns`](primitives/scaled-convolution/impl/rocm-columns), [`vulkan-columns`](primitives/scaled-convolution/impl/vulkan-columns), [`metal-columns`](primitives/scaled-convolution/impl/metal-columns) |
| [Short convolution](primitives/short-convolution/SPEC.md) (2 to 8 taps over a history, before Gated DeltaNet and Kimi Delta Attention or gated as in LFM2; inside a drafter's block with weights of each token) | `silu`, `silu_bf16`, `gated`, `block` | [`cpu-tr-infer`](primitives/short-convolution/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/short-convolution/impl/cuda-tr-infer), [`rocm-tr-infer`](primitives/short-convolution/impl/rocm-tr-infer), [`vulkan-tr-infer`](primitives/short-convolution/impl/vulkan-tr-infer), [`metal-tr-infer`](primitives/short-convolution/impl/metal-tr-infer) |
| [Sinkhorn residual](primitives/sinkhorn/SPEC.md) (mHC) | `split`, `pre`, `post` | [`cpu-avx512`](primitives/sinkhorn/impl/cpu-avx512), [`cuda-tr-infer`](primitives/sinkhorn/impl/cuda-tr-infer), [`rocm-fused`](primitives/sinkhorn/impl/rocm-fused), [`vulkan-subgroup`](primitives/sinkhorn/impl/vulkan-subgroup), [`metal-fused`](primitives/sinkhorn/impl/metal-fused) |
| [Sparse attention index](primitives/sparse-attention-index/SPEC.md) (DSA) | `score`, `select`, `index` | [`cpu-avx512`](primitives/sparse-attention-index/impl/cpu-avx512), [`cpu-tr-infer`](primitives/sparse-attention-index/impl/cpu-tr-infer), [`cuda-tiled`](primitives/sparse-attention-index/impl/cuda-tiled), [`cuda-strata`](primitives/sparse-attention-index/impl/cuda-strata), [`rocm-tiled`](primitives/sparse-attention-index/impl/rocm-tiled), [`vulkan-radix`](primitives/sparse-attention-index/impl/vulkan-radix), [`metal-tiled`](primitives/sparse-attention-index/impl/metal-tiled) |
| [Sum over two GPUs](primitives/peer-sum/SPEC.md) (two cards' partial results, summed on both; needs two NVIDIA GPUs that reach each other's memory) | `sum` | [`cuda-slender`](primitives/peer-sum/impl/cuda-slender), [`cuda-tr-infer`](primitives/peer-sum/impl/cuda-tr-infer) |
| [Wide residual](primitives/wide-residual/SPEC.md) (Mistral Large 5: streams with learned weights that do not depend on the token) | `read`, `write`, `write_read`, `read_rows` | [`cpu-tr-infer`](primitives/wide-residual/impl/cpu-tr-infer), [`cuda-tr-infer`](primitives/wide-residual/impl/cuda-tr-infer), [`rocm-tr-infer`](primitives/wide-residual/impl/rocm-tr-infer), [`vulkan-tr-infer`](primitives/wide-residual/impl/vulkan-tr-infer), [`metal-tr-infer`](primitives/wide-residual/impl/metal-tr-infer) |

`./lbb results` prints the recorded times of all of them, on an RTX PRO 6000, an RTX 4070, a
Radeon 8060S, an NVIDIA Thor and an M5 Ultra, and on one CPU thread of a Xeon Max 9470, a Ryzen 9 8945HX, an M5 Ultra and a Thor so far.

Each primitive is a directory:

```
primitives/<primitive>/
  SPEC.md          formulas, shapes, layouts
  reference.py     the same in plain float64 numpy; decides what is correct
  cases.py         test cases, benchmark cases, accuracy bounds
  vectors.json     a few stored results that keep the reference from drifting
  impl/<name>/     one implementation: kernels, binding.cpp (.mm for Metal), impl.json, licence text
  results/         recorded benchmarks
```

## Use an implementation

1. Check that the spec is what your model does; small differences between models are common.
2. Read the implementation's licence and its `origin` in `impl.json`.
3. Test it on your hardware.
4. Copy its kernel files and its licence text. They do not include anything else from this
   repository; the binding is only there for the test harness.

## Test and time

Needs Python 3.9 or later with numpy, CMake 3.24 or later, Ninja, and a C++17 compiler. What is built
depends on what is found: `nvcc` for CUDA, ROCm for ROCm (looked for in `/opt/rocm`), the Vulkan headers
and `glslc` for Vulkan, and Xcode for Metal.

```
cmake -B build -G Ninja && cmake --build build
./lbb list                              # implementations, licences and limits
./lbb test  sinkhorn                    # against the reference
./lbb bench sinkhorn/cuda-tr-infer      # test, then time
./lbb results sinkhorn                  # recorded times side by side
```

Times are for back-to-back calls with the inputs already in place: the median of 21 batches of at
least 20 ms. An implementation that fails its tests is not timed.

**Lossy implementations.** A few trade accuracy for speed and miss their primitive's accuracy bound on purpose.
Their `impl.json` says so under `lossy`, with the reason. `./lbb test` never calls them passed, but
"LOSSY, does not pass", with their largest error beside the bound (exit status 3), and every time of theirs
carries the error of that very case. So far:

| Implementation | What is rounded | Error of `y` on the benchmark cases: median token, worst token | Bound |
|---|---|---|---|
| [`moe-experts/cuda-strata-kq`](primitives/moe-experts/impl/cuda-strata-kq) | activations to 8 bits | 1.1 to 1.9%, 3.0% | 0.0003% |
| [`moe-experts/cuda-strata-fp4`](primitives/moe-experts/impl/cuda-strata-fp4) | activations to 4 bits | 12 to 14%, 32% | 0.0003% |
| [`kv-attention/cuda-tcgen05-lossy`](primitives/kv-attention/impl/cuda-tcgen05-lossy) | queries and softmax weights to float16, for a bfloat16 cache to bfloat16 | 0.0015 to 0.074% of `y`; 0.01% by the bound's measure, which allows for steep weights | 0.00015%, and 0.0003% from 10,000 positions on |

These are errors of one step on random inputs. What they do to a model's output has not been measured here.

- A GPU runs for half a second before it is timed, so that its clocks are up.
- On a GPU, calls of a few microseconds are often limited by how fast the CPU can launch them, not by
  the kernel.
- With several GPUs, choose one with `--device N`. Each back end counts them its own way, and
  `bench --save` records the name of the one used. What runs on two at once takes 0 and 1, or `--device A,B`; its time
  ends when both have finished.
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
- **A few files outside `impl/` come from other projects** and carry those projects' notices at the top.
  Copy the notice with the file. So far:
  [`quantized-matmul/ggml_tables.py`](primitives/quantized-matmul/ggml_tables.py), the tables of GGUF's
  IQ formats (MIT, copyright The ggml authors), which that primitive's `reference.py` reads;
  [`exl3-matmul/exl3_codebook.py`](primitives/exl3-matmul/exl3_codebook.py), the codebook and tile order of EXL3
  (MIT, copyright Turboderp), which that primitive's `reference.py` reads;
  [`gyro-matmul/gyro_codebook.py`](primitives/gyro-matmul/gyro_codebook.py), the codebook of the Gyro formats
  (MIT, copyright The ggml authors and AgentionAI (Laurent Zuijdwijk)), which that primitive's `reference.py` reads;
  [`strata-matmul/strata_tables.py`](primitives/strata-matmul/strata_tables.py), the codebooks of Strata's S1.25 and S2_E8P formats
  (MIT, copyright Niko1221 and the Strata contributors), which that primitive's `reference.py` reads.
