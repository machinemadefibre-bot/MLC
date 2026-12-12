#ifndef MLC_MATRIX_H
#define MLC_MATRIX_H
#include <stddef.h>

#if defined(_WIN32) && defined(MLC_MATRIX_SHARED)
# ifdef MLC_MATRIX_EXPORTS
#  define MLC_MATRIX_API __declspec(dllexport)
# else
#  define MLC_MATRIX_API __declspec(dllimport)
# endif
#elif defined(__GNUC__)
# define MLC_MATRIX_API __attribute__((visibility("default")))
#else
# define MLC_MATRIX_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum { MLC_MAT_TRANS_A = 1, MLC_MAT_TRANS_B = 2, MLC_MAT_ADD = 4 };
enum { MLC_MAT_OK = 0, MLC_MAT_INVALID = 1, MLC_MAT_OVERFLOW = 2 };
typedef struct mlc_matrix_pack mlc_matrix_pack;

/* Contiguous row-major operands. op(A) is m by k, op(B) is k by n.
   C is m by n and must not overlap either input. ADD accumulates into C.
   threads bounds parallelism per call, 0 selects automatically. Empty output
   is a no-op. For k=0 both inputs may be null. Returns MLC_MAT_* status.
   Fused operations and parallel vector reductions can affect rounding. */
MLC_MATRIX_API int mlc_matmul_f32(size_t m, size_t n, size_t k,
    const float *a, const float *b, float *c, unsigned flags, unsigned threads);
MLC_MATRIX_API int mlc_matmul_f64(size_t m, size_t n, size_t k,
    const double *a, const double *b, double *c, unsigned flags, unsigned threads);

/* Copy B once for repeated calls. Only TRANS_B applies when packing.
   Returns null on invalid input, size overflow or allocation failure.
   Packs are immutable and shareable. Release after the last use. */
MLC_MATRIX_API mlc_matrix_pack *mlc_pack_f32(size_t n, size_t k, const float *b, unsigned flags);
MLC_MATRIX_API mlc_matrix_pack *mlc_pack_f64(size_t n, size_t k, const double *b, unsigned flags);
MLC_MATRIX_API void mlc_pack_free(mlc_matrix_pack *b);

/* n, k and the original TRANS_B setting come from the pack.
   Only TRANS_A and ADD apply here. */
MLC_MATRIX_API int mlc_apply_f32(size_t m, const float *a,
    const mlc_matrix_pack *b, float *c, unsigned flags, unsigned threads);
MLC_MATRIX_API int mlc_apply_f64(size_t m, const double *a,
    const mlc_matrix_pack *b, double *c, unsigned flags, unsigned threads);
MLC_MATRIX_API const char *mlc_matrix_isa(void);

#ifdef __cplusplus
}
#endif
#endif
