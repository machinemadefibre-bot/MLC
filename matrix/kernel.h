#ifndef MLC_MATRIX_KERNEL_H
#define MLC_MATRIX_KERNEL_H

#include "mlc_matrix.h"

/* A is addressed as row * ar + p * ap. B is either dense (possibly
   transposed) or blocked as [column group][k][group width]. */
typedef struct {
    size_t m, n, k, ar, ap;
    const void *a, *b;
    void *c;
    unsigned trans_b, add, packed;
} mlc_product;

typedef void mlc_rows(const mlc_product *job, size_t row, size_t end,
                      size_t col, size_t limit);
mlc_rows mlc_scalar_f32, mlc_scalar_f64;
#ifdef MLC_MATRIX_NEON
mlc_rows mlc_neon_f32, mlc_neon_f64;
#endif
#ifdef MLC_MATRIX_SSE2
mlc_rows mlc_sse2_f32, mlc_sse2_f64;
#endif
#ifdef MLC_MATRIX_AVX2
mlc_rows mlc_avx2_f32, mlc_avx2_f64;
#endif

#endif
