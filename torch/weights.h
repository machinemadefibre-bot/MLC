#ifndef MLC_TORCH_WEIGHTS_H
#define MLC_TORCH_WEIGHTS_H

#include "mlc.h"

#if defined(_WIN32) && defined(MLC_TORCH_SHARED)
# ifdef MLC_TORCH_EXPORTS
#  define MLC_TORCH_API __declspec(dllexport)
# else
#  define MLC_TORCH_API __declspec(dllimport)
# endif
#elif defined(__GNUC__)
# define MLC_TORCH_API __attribute__((visibility("default")))
#else
# define MLC_TORCH_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MLC_F32, MLC_F16, MLC_BF16, MLC_F64, MLC_I8, MLC_I16, MLC_I32, MLC_I64,
    MLC_U8, MLC_U16, MLC_U32, MLC_U64, MLC_BOOL
} mlc_dtype;

typedef struct mlc_weights mlc_weights;

/* Immutable view valid until mlc_weights_close. Shape, stride, count and
 * offset are in elements. Storage may be shared, unaligned and non-native
 * endian. Use the copy functions to materialize a dense row-major tensor. */
typedef struct {
    const char *name;
    mlc_dtype dtype;
    size_t rank, count;
    const size_t *shape, *stride;
    const uint8_t *storage;
    size_t storage_bytes, offset;
    int big_endian;
} mlc_weight;

/* Read a torch.save state dictionary (stored ZIP), torch.export archive
 * or safetensors file. load takes a UTF-8 path and owns the file contents.
 * open borrows the caller's immutable bytes until close. On error *out
 * is NULL. Neither entry point imports Python or invokes pickle globals. */
MLC_TORCH_API int mlc_weights_load(const char *path, mlc_weights **out);
/* Prefer a read-only file mapping, falling back to an owned copy when
 * mapping is unavailable. The file must remain unchanged, including its
 * length, through mlc_weights_close. Use load for a private snapshot. */
MLC_TORCH_API int mlc_weights_map(const char *path, mlc_weights **out);
MLC_TORCH_API int mlc_weights_open(const void *bytes, size_t length, mlc_weights **out);
MLC_TORCH_API void mlc_weights_close(mlc_weights *weights);
MLC_TORCH_API size_t mlc_weights_count(const mlc_weights *weights);
MLC_TORCH_API const mlc_weight *mlc_weights_at(const mlc_weights *weights, size_t index);
MLC_TORCH_API const mlc_weight *mlc_weights_find(const mlc_weights *weights, const char *name);

/* Borrow the serialized graph JSON from a torch.export archive, without
 * a trailing NUL. A missing graph returns NULL and length zero. */
MLC_TORCH_API const uint8_t *mlc_weights_graph(const mlc_weights *weights, size_t *length);

/* Pass a view from at/find and a separate output buffer. copy preserves
 * dtype in native byte order. f32 converts to float, capacity in floats. */
MLC_TORCH_API size_t mlc_dtype_size(mlc_dtype dtype);
MLC_TORCH_API int mlc_weight_copy(const mlc_weight *weight, void *output, size_t bytes);
MLC_TORCH_API int mlc_weight_f32(const mlc_weight *weight, float *output, size_t capacity);

/* Native-endian MLC_F16 or MLC_BF16. The 16-bit buffer may be unaligned.
 * Buffers are disjoint and borrowed. A count of zero needs no buffers.
 * Widening preserves every bit. Narrowing rounds to nearest, ties to even,
 * retaining the sign and high payload bits of NaNs (at least one set bit). */
MLC_TORCH_API int mlc_f16_to_f32(mlc_dtype type, const void *src, float *dst, size_t count);
MLC_TORCH_API int mlc_f32_to_f16(mlc_dtype type, const float *src, void *dst, size_t count);

#ifdef __cplusplus
}
#endif
#endif
