#ifndef MLC_LLAMA_H
#define MLC_LLAMA_H

#include <mlc/torch/weights.h>

#if defined(_WIN32) && defined(MLC_LLM_SHARED)
# ifdef MLC_LLM_EXPORTS
#  define MLC_LLM_API __declspec(dllexport)
# else
#  define MLC_LLM_API __declspec(dllimport)
# endif
#elif defined(__GNUC__)
# define MLC_LLM_API __attribute__((visibility("default")))
#else
# define MLC_LLM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlc_llama mlc_llama;
typedef struct {
    size_t layers, heads, kv_heads, context;
    float rope_theta, rms_eps;
    int tie_embeddings;
} mlc_llama_config;

/* Bias-free Llama decoder, HF split-half RoPE, SwiGLU, MHA or GQA.
 * Copies the supplied state dictionary and owns one KV cache. The caller
 * may close weights on return. Returns NULL on invalid layout or OOM. */
MLC_LLM_API mlc_llama *mlc_llama_create(const mlc_weights *weights,
    const mlc_llama_config *config);
/* Start an independent sequence sharing the immutable model. Copy only
 * the first prefix cached tokens (zero starts empty). Returns NULL if the
 * prefix is unavailable or allocation fails. The source is unchanged.
 * Append with run(child, prefix, ...). Each handle has private logits and
 * can be freed in any order. On platforms lacking atomic operations,
 * serialize fork/free for all handles sharing the same weights. */
MLC_LLM_API mlc_llama *mlc_llama_fork(const mlc_llama *source, size_t prefix);
MLC_LLM_API void mlc_llama_free(mlc_llama *model);
MLC_LLM_API size_t mlc_llama_vocab(const mlc_llama *model);

/* Keep the first prefix cached tokens (zero starts a new sequence), then
 * append count > 0 token IDs. The result is vocab floats for the last token,
 * owned by model until the next call. NULL indicates invalid input and
 * leaves the previous cache intact. Use each model exclusively. threads is
 * the per-call thread budget, zero selects automatically. */
MLC_LLM_API const float *mlc_llama_run(mlc_llama *model, size_t prefix,
    const size_t *tokens, size_t count, unsigned threads);

#ifdef __cplusplus
}
#endif
#endif
