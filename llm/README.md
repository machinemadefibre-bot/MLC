# Llama inference

Link `mlc::llm` and include `<mlc/llm/llama.h>`. This CPU decoder handles
one sequence per instance with a private key/value cache. It accepts token
IDs and returns FP32 logits. Tokenization and the sampling policy belong to
the caller.

Provide one bias-free Llama state dictionary via `mlc_weights_load` or
`mlc_weights_open`. The layout uses full-head, unscaled, split-half rotary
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
weights handle after construction.

Call `mlc_llama_run(m, 0, ids, count, threads)` to process a prompt.
Pick one of the `mlc_llama_vocab(m)` logits, then use
`mlc_llama_run(m, count, &next_id, 1, threads)` and advance the prefix by
one. Passing a smaller prefix discards the old suffix. Copy logits before
the next call if they need to be retained. Release the instance with
`mlc_llama_free`. A single instance requires exclusive access during
inference. Floating-point reductions can differ by ISA and batch length.

The per-call thread budget covers projection panels, attention heads,
activation rows and vocabulary projection. Workers share one queue for the
call. Matrix kernels run on their calling worker to avoid nested parallelism.
The Windows implementation returns workers to the system pool on completion.
POSIX workers join before return. When threading is disabled or unavailable
the caller processes the same work sequentially.
