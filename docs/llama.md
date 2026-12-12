# Llama inference

After [installing the SDK](guide.md), link the decoder in your CMake project.

```cmake
find_package(mlc 1.2 CONFIG REQUIRED COMPONENTS llm)
target_link_libraries(my_app PRIVATE mlc::llm)
```

Include `<mlc/llm/llama.h>`. This CPU decoder handles
one sequence per instance with a private key/value cache. It accepts token
IDs and returns FP32 logits. Tokenization and the sampling policy belong to
the caller.

This decoder has its own CPU inference API. For a trainable model with
scaled dot-product attention, see [native graphs](guide.md#tokens-and-attention).

Provide one bias-free Llama state dictionary with [`mlc_weights_load`,
`mlc_weights_map` or `mlc_weights_open`](pytorch.md#load-only-the-weights).

The layout uses full-head, unscaled, split-half rotary
embeddings and SwiGLU. MHA and GQA are supported. The following tensors
are the complete dictionary. All names end in `.weight`.

| Name before the suffix | Shape |
|---|---|
| model.embed_tokens | vocab × D |
| model.layers.i.input_layernorm, model.layers.i.post_attention_layernorm | D |
| model.layers.i.self_attn.q_proj, model.layers.i.self_attn.o_proj | D × D |
| model.layers.i.self_attn.k_proj, model.layers.i.self_attn.v_proj | K × D |
| model.layers.i.mlp.gate_proj, model.layers.i.mlp.up_proj | H × D |
| model.layers.i.mlp.down_proj | D × H |
| model.norm | D |
| lm_head, omitted for tied embeddings | vocab × D |

Layer indices start at zero. D is the residual width, H is the intermediate
width and K equals `kv_heads * (D / heads)`. The head width must be even
and each KV head serves an equal number of query heads. Pass the layer
count, head counts, rotary base, RMS epsilon and embedding sharing from
the checkpoint configuration. Choose context for the longest sequence
including generation. Construction copies parameters, packs the layer
projections and allocates working memory for that context. Close the
weights handle after construction with `mlc_llama_create`.

Call `mlc_llama_run(m, 0, ids, count, threads)` to process a prompt.
Pick one of the `mlc_llama_vocab(m)` logits, then use
`mlc_llama_run(m, count, &next_id, 1, threads)` and advance the prefix by
one. Passing a smaller prefix discards the old suffix. Copy logits before
the next call if they need to be retained. Release the instance with
`mlc_llama_free`. A single instance requires exclusive access during
inference. Floating-point reductions can differ by ISA and batch length.

## Branch from a prompt

After processing a prompt, call `mlc_llama_fork(m, prefix)` to reuse a
cached prefix for a different continuation. The child shares immutable
model weights and copies the first `prefix` tokens of the key/value cache.
It has its own logits and cache. Use zero for an empty sequence. An
unavailable prefix or allocation failure returns `NULL`.

Append with `mlc_llama_run(child, prefix, &next_id, 1, threads)`.
The source remains unchanged. Free the handles in any order. On platforms
without atomic operations, serialize fork and free calls for all handles
sharing weights.

## Threading

The per-call thread budget covers projection panels, attention heads,
activation rows and vocabulary projection. Workers share one queue for the
call. Matrix kernels run on their calling worker to avoid nested parallelism.
The Windows implementation returns workers to the system pool on completion.
POSIX workers join before return. When threading is disabled or unavailable
the caller processes the same work sequentially.
