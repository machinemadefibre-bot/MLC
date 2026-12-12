#ifndef MLC_TORCH_ATTENTION_H
#define MLC_TORCH_ATTENTION_H

#include "weights.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dense row-major Q [...,L,D], K [...,S,D], V [...,S,W]. Leading axes
 * broadcast. The optional mask broadcasts over [...,L,S]. Rank zero
 * omits the mask. Boolean values are 1 to keep and 0 to exclude. */
typedef struct {
    size_t rank;
    const size_t *dims;
    float *data, *grad;
} mlc_attention_tensor;
typedef struct {
    mlc_attention_tensor q, k, v, mask, y;
    float scale, dropout;
    int has_scale, causal, gqa, boolean;
    uint64_t key;
} mlc_attention;

/* Set y.rank to max(q.rank,k.rank,v.rank). On success, dims receives
 * y.rank extents and *scratch the number of floats for either pass.
 * Zero scratch means shape inference only. Rebind concrete dimensions
 * and repeat shape before running, also after a change to causal. */
MLC_TORCH_API int mlc_attention_shape(const mlc_attention *a, size_t *dims, size_t *scratch);

/* Pass the bound shapes, returned y.dims and separate scratch storage.
 * The descriptor is copied on entry. Buffers remain caller-owned.
 * Forward writes y.data. Reverse reads y.grad and adds to each supplied
 * Q, K, V and additive mask gradient. Preserve forward inputs and settings,
 * including the key, to regenerate the dropout mask for reverse. */
MLC_TORCH_API void mlc_attention_run(const mlc_attention *a, float *scratch, int reverse, unsigned threads);

/* DAZ can make a subnormal compare equal to zero. IEEE binary32
 * encodings are ordered as unsigned words over the nonnegative range.
 * Accept both signed zeros and use the same classification when sampling. */
enum { MLC_NO_DROPOUT, MLC_RANDOM_DROPOUT, MLC_FULL_DROPOUT, MLC_BAD_PROBABILITY };
static inline int mlc_dropout_mode(float p) {
    uint32_t bits;
    memcpy(&bits, &p, sizeof bits);
    if (!(bits & UINT32_C(0x7fffffff))) return MLC_NO_DROPOUT;
    if (bits < UINT32_C(0x3f800000)) return MLC_RANDOM_DROPOUT;
    return bits == UINT32_C(0x3f800000) ? MLC_FULL_DROPOUT : MLC_BAD_PROBABILITY;
}

/* Stateless, deterministic dropout in forward and reverse. */
static inline uint64_t mlc_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline int mlc_dropout_keep(uint64_t key, size_t element, float p) {
    int mode = mlc_dropout_mode(p);
    return mode == MLC_NO_DROPOUT || (mode == MLC_RANDOM_DROPOUT &&
        mlc_mix64(key + element) >= (uint64_t)((double)p * 0x1p64));
}

#ifdef __cplusplus
}
#endif
#endif
