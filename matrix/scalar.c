#include "kernel.h"

#define MAT_SCALAR(type, suffix) \
void mlc_scalar_##suffix(const mlc_product *job, size_t row, size_t end, \
                         size_t col, size_t limit) { \
    const type *a = job->a, *b = job->b; \
    type *c = job->c; \
    size_t n = job->n, k = job->k; \
    for (size_t i = row; i < end; ++i) { \
        for (size_t j = col; j < limit; ++j) { \
            type sum = job->add ? c[i*n+j] : 0; \
            for (size_t p = 0; p < k; ++p) \
                sum += a[i*job->ar+p*job->ap] * b[job->trans_b ? j*k+p : p*n+j]; \
            c[i*n+j] = sum; \
        } \
    } \
}

MAT_SCALAR(float, f32)
MAT_SCALAR(double, f64)
